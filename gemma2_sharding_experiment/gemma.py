# Adapted from the jax-iopddl Gemma examples (MIT).
# Copyright (c) Christoph Staudt and Mark Blacher.

"""Frozen INT8 Gemma 2 27B training and autoregressive inference."""

from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from experiment import OUTPUT_TOKENS, PROMPT_LENGTHS

RANK = 16
WORKLOAD_SEED = 42

def parameter_shapes(config):
    hidden = config["hidden_size"]
    inner = config["intermediate_size"]
    query = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    shapes = {
        "model.embed_tokens.weight": (config["vocab_size"], hidden),
        "model.norm.weight": (hidden,),
    }
    for i in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{i}."
        shapes.update({
            prefix + "self_attn.q_proj.weight": (query, hidden),
            prefix + "self_attn.k_proj.weight": (kv, hidden),
            prefix + "self_attn.v_proj.weight": (kv, hidden),
            prefix + "self_attn.o_proj.weight": (hidden, query),
            prefix + "mlp.gate_proj.weight": (inner, hidden),
            prefix + "mlp.up_proj.weight": (inner, hidden),
            prefix + "mlp.down_proj.weight": (hidden, inner),
        })
        for norm in ("input_layernorm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            shapes[prefix + norm + ".weight"] = (hidden,)
    return shapes


def parameter_schema(config):
    schema = {}
    int8 = config.get("quantization_config", {}).get("load_in_8bit", False)
    for name, shape in parameter_shapes(config).items():
        if int8 and len(shape) == 2 and name != "model.embed_tokens.weight":
            schema[name] = ("I8", shape)
            schema[name.removesuffix("weight") + "SCB"] = ("F32", (shape[0],))
        else:
            schema[name] = ("BF16", shape)
    return schema


def load_weights(checkpoint, schema, shardings):
    import jax
    from safetensors import safe_open

    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        weight_map = dict.fromkeys(schema, "model.safetensors")
    by_file = defaultdict(list)
    for name in schema:
        by_file[weight_map[name]].append(name)
    weights = {}
    for filename, names in by_file.items():
        with safe_open(checkpoint / filename, framework="numpy") as source:
            for name in names:
                dtype, shape = schema[name]
                tensor = source.get_slice(name)
                if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != dtype:
                    raise ValueError(f"Unexpected shape or dtype for {name}")
                # Upload each device's slice in the executable's selected layout.
                # A replicated weight sends the full tensor to each device.
                data = source.get_tensor(name)
                weights[name] = jax.make_array_from_callback(
                    shape, shardings[name], lambda index: data[index]
                ).block_until_ready()
                del data
    return weights


def rms_norm(x, weight, epsilon, *, precise=False):
    import jax.numpy as jnp
    from jax import lax

    y = x.astype(jnp.float32)
    if precise:
        import jax

        # Widen short decode reductions to stabilize BF16 rounding across layouts.
        with jax.enable_x64():
            total = jnp.sum(jnp.square(y), axis=-1, keepdims=True, dtype=jnp.float64)
        variance = total.astype(jnp.float32) / y.shape[-1]
    else:
        variance = jnp.mean(jnp.square(y), axis=-1, keepdims=True)
    y = y * lax.rsqrt(variance + epsilon)
    return (y * (1 + weight.astype(jnp.float32))).astype(x.dtype)


def softcap(x, cap):
    import jax.numpy as jnp

    return jnp.tanh(x / cap) * cap if cap is not None else x


def gemma_logits(weights, x, config, *, last_only=True):
    states = x[:, -1:, :] if last_only else x
    states = rms_norm(states, weights["model.norm.weight"], config["rms_norm_eps"])
    embedding = weights["model.embed_tokens.weight"]
    # Keep the direction of the tied embedding visible to auto-sharding.
    if last_only:
        # Keep vocabulary scores and their cross-device sum in FP32 for argmax.
        import jax.numpy as jnp

        scores = jnp.matmul(states, embedding.T, preferred_element_type=jnp.float32)
    else:
        scores = states @ embedding.T
    logits = softcap(scores, config.get("final_logit_softcapping"))
    return logits[:, 0, :] if last_only else logits


def training_forward(config, training_linear):
    import jax
    import jax.numpy as jnp

    head_dim = config["head_dim"]
    kv_heads = config["num_key_value_heads"]
    groups = config["num_attention_heads"] // kv_heads
    layer_types = config.get("layer_types") or [
        "sliding_attention" if i % 2 == 0 else "full_attention"
        for i in range(config["num_hidden_layers"])
    ]
    rope_theta = (config.get("rope_parameters") or {}).get(
        "rope_theta", config.get("rope_theta", 10000)
    )
    attention_scale = config["query_pre_attn_scalar"] ** -0.5
    attention_cap = config.get("attn_logit_softcapping")

    def norm(x, weight):
        return rms_norm(x, weight, config["rms_norm_eps"])

    def rotate(x, cos, sin):
        left, right = jnp.split(x, 2, axis=-1)
        return x * cos + jnp.concatenate((-right, left), axis=-1) * sin

    def forward(weights, adapters, inputs):
        positions = jnp.arange(inputs.shape[1])
        embedding = weights["model.embed_tokens.weight"]
        x = embedding[inputs] * jnp.asarray(math.sqrt(config["hidden_size"]), embedding.dtype)
        inverse_freq = rope_theta ** (-jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
        angles = positions[:, None] * inverse_freq[None, :]
        angles = jnp.concatenate((angles, angles), axis=-1)[None, :, None, :]
        cos, sin = jnp.cos(angles).astype(x.dtype), jnp.sin(angles).astype(x.dtype)
        distance = positions[:, None] - positions[None, :]
        causal = distance >= 0
        sliding = causal & (distance < config["sliding_window"])
        for i, layer_type in enumerate(layer_types):
            prefix = f"model.layers.{i}."

            def weight(name):
                return weights[prefix + name + ".weight"]

            def linear(value, name):
                return training_linear(value, weight(name), weights[prefix + name + ".SCB"],
                                       adapters[prefix + name + ".weight"])

            residual = x
            x = norm(x, weight("input_layernorm"))
            q = linear(x, "self_attn.q_proj")
            k = linear(x, "self_attn.k_proj")
            v = linear(x, "self_attn.v_proj")
            q = rotate(q.reshape(*x.shape[:2], kv_heads * groups, head_dim), cos, sin)
            q = q.reshape(*x.shape[:2], kv_heads, groups, head_dim)
            k = rotate(k.reshape(*x.shape[:2], kv_heads, head_dim), cos, sin)
            v = v.reshape(k.shape)
            scores = jnp.einsum("bthgd,bshd->bhgts", q, k) * attention_scale
            scores = softcap(scores, attention_cap)
            mask = sliding if layer_type == "sliding_attention" else causal
            scores = jnp.where(mask, scores, -jnp.inf)
            probs = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(x.dtype)
            attended = jnp.einsum("bhgts,bshd->bthgd", probs, v)
            x = linear(attended.reshape(*x.shape[:2], -1), "self_attn.o_proj")
            x = residual + norm(x, weight("post_attention_layernorm"))
            residual = x
            x = norm(x, weight("pre_feedforward_layernorm"))
            gate = linear(x, "mlp.gate_proj")
            gate = jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(x.dtype)
            x = linear(gate * linear(x, "mlp.up_proj"), "mlp.down_proj")
            x = residual + norm(x, weight("post_feedforward_layernorm"))
        return gemma_logits(weights, x, config, last_only=False)

    return forward


def adapter_shapes(schema, rank):
    return {name: ((shape[1], rank), (rank, shape[0]))
            for name, (dtype, shape) in schema.items() if dtype == "I8"}


def make_step(config, rank, alpha, learning_rate, weight_decay):
    import jax
    import jax.numpy as jnp
    from jax import lax

    def dequantize(weight, scale, dtype):
        return (weight.astype(jnp.float32) * (scale[:, None] / 127)).astype(dtype)

    def project(x, weight, scale):
        return lax.dot_general(x, dequantize(weight, scale, x.dtype),
                               (((x.ndim - 1,), (1,)), ((), ())))

    @jax.custom_vjp
    def frozen_project(x, weight, scale):
        return project(x, weight, scale)

    def project_fwd(x, weight, scale):
        return project(x, weight, scale), (weight, scale)

    def project_bwd(residual, grad):
        # Reconstruct the frozen weights for the input gradient. Carry INT8
        # storage through autodiff without retaining a BF16 weight copy.
        weight, scale = residual
        matrix = dequantize(weight, scale, grad.dtype)
        return grad @ matrix, None, None

    frozen_project.defvjp(project_fwd, project_bwd)

    def linear(x, weight, scale, adapter):
        a, b = adapter
        projected = (x @ a.astype(x.dtype)) @ b.astype(x.dtype)
        return frozen_project(x, weight, scale) + projected * (alpha / rank)

    forward = training_forward(config, linear)

    def loss_sum(adapters, weights, batch):
        tokens, targets, mask = batch
        logits = forward(weights, adapters, tokens).astype(jnp.float32)
        target_logits = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
        losses = jax.nn.logsumexp(logits, axis=-1) - target_logits
        return jnp.sum(jnp.where(mask, losses, 0))

    loss_and_grad = jax.value_and_grad(loss_sum)

    def step(weights, state, batch):
        adapters, first, second, count = state

        def accumulate(carry, microbatch):
            loss, gradients = loss_and_grad(adapters, weights, microbatch)
            total, summed = carry
            return (total + loss, jax.tree.map(jnp.add, summed, gradients)), None

        zeros = jax.tree.map(jnp.zeros_like, adapters)
        with jax.named_scope("gradient_accumulation"):
            (total, summed), _ = lax.scan(accumulate, (jnp.float32(0), zeros), batch)
        n = jnp.maximum(jnp.sum(batch[2]), 1).astype(jnp.float32)
        gradients = jax.tree.map(lambda g: g / n, summed)
        with jax.named_scope("adamw"):
            count = count + 1
            first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, gradients)
            second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * jnp.square(g), second, gradients)
            correct_m = 1 - 0.9 ** count
            correct_v = 1 - 0.999 ** count

            def update(p, m, v):
                direction = (m / correct_m) / (jnp.sqrt(v / correct_v) + 1e-8)
                return p - learning_rate * (direction + weight_decay * p)

            adapters = jax.tree.map(update, adapters, first, second)

        gradient_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(gradients)))
        return (adapters, first, second, count), (total / n, gradient_norm)

    return step


class Workload:
    replicated_args = (2,)

    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint
        config = json.loads((checkpoint / "config.json").read_text())
        if (config["model_type"] != "gemma2" or config["num_hidden_layers"] != 46
                or not config["quantization_config"]["load_in_8bit"]
                or not config.get("tie_word_embeddings", True) or config.get("attention_bias")):
            raise ValueError("Expected the frozen Gemma 2 27B INT8 checkpoint")
        self.schema = parameter_schema(config)
        self.shapes = adapter_shapes(self.schema, RANK)
        self.rng = np.random.default_rng(WORKLOAD_SEED)
        ids = self.rng.integers(3, config["vocab_size"], size=(2, 2, 129), dtype=np.int32)
        ids[..., 0] = config["bos_token_id"]
        mask = np.broadcast_to(np.arange(128) >= 32, (2, 2, 128))
        self.batch = (np.ascontiguousarray(ids[..., :-1]), np.ascontiguousarray(ids[..., 1:]), mask)
        self.step = make_step(config, RANK, 2 * RANK, 1e-4, 0.01)

    def abstract_inputs(self):
        import jax
        import jax.numpy as jnp

        dtype = {"BF16": jnp.bfloat16, "I8": jnp.int8, "F32": jnp.float32}
        weights = {name: jax.ShapeDtypeStruct(shape, dtype[kind])
                   for name, (kind, shape) in self.schema.items()}
        adapters = {name: tuple(jax.ShapeDtypeStruct(shape, jnp.float32) for shape in pair)
                    for name, pair in self.shapes.items()}
        state = (adapters,) * 3 + (jax.ShapeDtypeStruct((), jnp.int32),)
        batch = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in self.batch)
        return weights, state, batch

    def save_batch(self, path):
        np.savez(path, tokens=self.batch[0], targets=self.batch[1], mask=self.batch[2])

    def inputs(self, executable):
        import jax

        (weight_layout, state_layout, batch_layout), _ = executable.input_shardings
        weights = load_weights(self.checkpoint, self.schema, weight_layout)
        adapters = {
            name: (self.rng.standard_normal(a, dtype=np.float32) * a[0] ** -0.5, np.zeros(b, np.float32))
            for name, (a, b) in self.shapes.items()
        }
        zeros = jax.tree.map(np.zeros_like, adapters)
        state = jax.device_put((adapters, zeros, zeros, np.int32(0)), state_layout)
        return weights, state, jax.device_put(self.batch, batch_layout)


def bnb_int8_linear(x, weight, weight_scale, threshold):
    import jax.numpy as jnp
    from jax import lax

    x_fp16 = x.astype(jnp.float16).astype(jnp.float32)
    outliers = (jnp.abs(x_fp16) >= threshold if threshold > 0 else
                jnp.zeros(x.shape, dtype=jnp.bool_))
    outlier_columns = jnp.any(outliers, axis=tuple(range(x.ndim - 1)))
    scale = jnp.max(jnp.where(outliers, 0, jnp.abs(x_fp16)), axis=-1, keepdims=True)
    scaled = x_fp16 * (127 / jnp.where(scale > 0, scale, 1))
    rounded = jnp.rint(jnp.clip(scaled, -127, 127)).astype(jnp.int8)
    quantized = jnp.where(outlier_columns, jnp.int8(0), rounded)
    contraction = (((x.ndim - 1,), (1,)), ((), ()))
    accum = lax.dot_general(quantized, weight, contraction, preferred_element_type=jnp.int32)
    base = (accum.astype(jnp.float32) * (scale * weight_scale) * 6.200124e-05).astype(x.dtype)
    if threshold <= 0:
        return base

    # With no selected columns this dot adds zero. Keep it in the parent mesh
    # so Shardy need not import two conditional regions for every projection.
    selected = jnp.where(outlier_columns, x, 0)
    dequantized = (weight.astype(jnp.float32) * (weight_scale[:, None] / 127)).astype(x.dtype)
    correction = lax.dot_general(selected, dequantized, contraction, preferred_element_type=jnp.float32)
    return (base.astype(jnp.float32) + correction).astype(x.dtype)


def inference_prompt(workload):
    """Load the pretokenized reading-comprehension prompt for this length."""
    length = PROMPT_LENGTHS[workload]
    path = Path(__file__).with_name(f"prompt-{length}.json")
    tokens = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int32)
    if tokens.shape != (length,):
        raise ValueError(f"{path.name} must contain exactly {length} token IDs")
    return tokens[None, :]


def make_generate(config, output_tokens):
    """Dense prefill followed by greedy decoding with a fixed-size KV cache."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    head_dim = config["head_dim"]
    kv_heads = config["num_key_value_heads"]
    groups = config["num_attention_heads"] // kv_heads
    layer_types = config.get("layer_types") or [
        "sliding_attention" if i % 2 == 0 else "full_attention"
        for i in range(config["num_hidden_layers"])
    ]
    rope_theta = (config.get("rope_parameters") or {}).get(
        "rope_theta", config.get("rope_theta", 10000)
    )
    attention_scale = config["query_pre_attn_scalar"] ** -0.5
    attention_cap = config.get("attn_logit_softcapping")
    threshold = config["quantization_config"].get("llm_int8_threshold", 6.0)

    def rotate(x, cos, sin):
        left, right = jnp.split(x, 2, axis=-1)
        return x * cos + jnp.concatenate((-right, left), axis=-1) * sin

    def forward(weights, ids, positions, cache, cache_length):
        embedding = weights["model.embed_tokens.weight"]
        x = embedding[ids] * jnp.asarray(math.sqrt(config["hidden_size"]), embedding.dtype)
        input_length = x.shape[1]
        precise = input_length == 1
        inverse_freq = rope_theta ** (-jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
        angles = positions[:, None] * inverse_freq[None, :]
        angles = jnp.concatenate((angles, angles), axis=-1)[None, :, None, :]
        cos, sin = jnp.cos(angles).astype(x.dtype), jnp.sin(angles).astype(x.dtype)
        keys = jnp.arange(input_length if cache is None else cache_length)
        distance = positions[:, None] - keys[None, :]
        causal = distance >= 0
        sliding = causal & (distance < config["sliding_window"])
        updated = []
        for i, layer_type in enumerate(layer_types):
            prefix = f"model.layers.{i}."

            def weight(name):
                return weights[prefix + name + ".weight"]

            def linear(value, name):
                return bnb_int8_linear(value, weight(name), weights[prefix + name + ".SCB"], threshold)

            def norm(value, name):
                return rms_norm(value, weight(name), config["rms_norm_eps"], precise=precise)

            residual = x
            x = norm(x, "input_layernorm")
            q = linear(x, "self_attn.q_proj")
            k = linear(x, "self_attn.k_proj")
            v = linear(x, "self_attn.v_proj")
            q = rotate(q.reshape(*x.shape[:2], kv_heads * groups, head_dim), cos, sin)
            q = q.reshape(*x.shape[:2], kv_heads, groups, head_dim)
            k = rotate(k.reshape(*x.shape[:2], kv_heads, head_dim), cos, sin)
            v = v.reshape(k.shape)
            if cache is None:
                padding = ((0, 0), (0, cache_length - input_length), (0, 0), (0, 0))
                updated.append((jnp.pad(k, padding), jnp.pad(v, padding)))
            else:
                old_k, old_v = cache[i]
                k = lax.dynamic_update_slice_in_dim(old_k, k, positions[0], axis=1)
                v = lax.dynamic_update_slice_in_dim(old_v, v, positions[0], axis=1)
                updated.append((k, v))
            scores = jnp.einsum("bthgd,bshd->bhgts", q, k) * attention_scale
            scores = softcap(scores, attention_cap)
            mask = sliding if layer_type == "sliding_attention" else causal
            scores = jnp.where(mask, scores, -jnp.inf)
            probs = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(x.dtype)
            attended = jnp.einsum("bhgts,bshd->bthgd", probs, v)
            x = linear(attended.reshape(*x.shape[:2], -1), "self_attn.o_proj")
            x = residual + norm(x, "post_attention_layernorm")
            residual = x
            x = norm(x, "pre_feedforward_layernorm")
            gate = linear(x, "mlp.gate_proj")
            gate = jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(x.dtype)
            x = linear(gate * linear(x, "mlp.up_proj"), "mlp.down_proj")
            x = residual + norm(x, "post_feedforward_layernorm")
        return gemma_logits(weights, x, config), tuple(updated)

    def generate(weights, prompt):
        prompt_length = prompt.shape[1]
        cache_length = prompt_length + output_tokens - 1
        with jax.named_scope("gemma_prefill"):
            logits, cache = forward(weights, prompt, jnp.arange(prompt_length), None, cache_length)
            first = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            tokens = jnp.zeros((prompt.shape[0], output_tokens), dtype=jnp.int32)
            tokens = tokens.at[:, 0].set(first)

        def body(i, carry):
            tokens, previous, cache = carry
            with jax.named_scope("gemma_decode"):
                pos = (prompt_length + i).reshape(1)
                logits, cache = forward(weights, previous[:, None], pos, cache, cache_length)
                token = jnp.argmax(logits, axis=-1).astype(jnp.int32)
                tokens = tokens.at[:, i + 1].set(token)
            return tokens, token, cache

        tokens, _, _ = lax.fori_loop(0, output_tokens - 1, body, (tokens, first, cache))
        return tokens

    return generate


class InferenceWorkload:
    replicated_args = (1,)

    def __init__(self, checkpoint, workload):
        self.checkpoint = checkpoint
        config = json.loads((checkpoint / "config.json").read_text())
        if (config["model_type"] != "gemma2" or config["num_hidden_layers"] != 46
                or not config["quantization_config"]["load_in_8bit"]
                or not config.get("tie_word_embeddings", True) or config.get("attention_bias")):
            raise ValueError("Expected the frozen Gemma 2 27B INT8 checkpoint")
        self.schema = parameter_schema(config)
        self.prompt = inference_prompt(workload)
        self.vocab_size = config["vocab_size"]
        if (int(self.prompt[0, 0]) != config["bos_token_id"] or self.prompt.min() < 0
                or self.prompt.max() >= self.vocab_size
                or self.prompt.shape[1] + OUTPUT_TOKENS > config["max_position_embeddings"]):
            raise ValueError("The fixed inference prompt is incompatible with the checkpoint")
        self.step = make_generate(config, OUTPUT_TOKENS)

    def abstract_inputs(self):
        import jax
        import jax.numpy as jnp

        dtype = {"BF16": jnp.bfloat16, "I8": jnp.int8, "F32": jnp.float32}
        weights = {name: jax.ShapeDtypeStruct(shape, dtype[kind])
                   for name, (kind, shape) in self.schema.items()}
        return weights, jax.ShapeDtypeStruct(self.prompt.shape, self.prompt.dtype)

    def save_batch(self, path):
        np.savez(path, tokens=self.prompt)

    def inputs(self, executable):
        import jax

        (weight_layout, prompt_layout), _ = executable.input_shardings
        weights = load_weights(self.checkpoint, self.schema, weight_layout)
        return weights, jax.device_put(self.prompt, prompt_layout)


def workload_for(checkpoint, workload):
    if workload == "sft":
        return Workload(checkpoint)
    return InferenceWorkload(checkpoint, workload)
