# Alice output comparison

Each entry is a 32-token greedy continuation. Counts are for distinct V100 layouts. A repeated assignment across checkpoints contributes once. IDs and exact whitespace are retained in [the timing evidence](evidence.json).

## 512 input tokens

### A6000 reference

```text
 out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket or a watch to take out of it.


```

### 16 V100 layouts · 32/32 matching positions

```text
 out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket or a watch to take out of it.


```

## 2,048 input tokens

### A6000 reference

```text
 out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket or a watch to take out of it.

```

### 20 V100 layouts · 32/32 matching positions

```text
 out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket or a watch to take out of it.

```

### 1 V100 layout · 29/32 matching positions, first difference at token 9

```text
 out a watch from its waistcoat pocket. Alice was surprised because she had never seen a rabbit with a waistcoat pocket or a watch to take out of it.

```

## 8,160 input tokens

### A6000 reference

```text
 took out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket or a watch to take out of it.
```

### 8 V100 layouts · 26/32 matching positions, first difference at token 27

```text
 took out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket or a watch before.

Question: What
```

### 4 V100 layouts · 23/32 matching positions, first difference at token 24

```text
 took out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket before.
5/5
5/
```

### 2 V100 layouts · 26/32 matching positions, first difference at token 27

```text
 took out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket or a watch before.
5/5
```

### 1 V100 layout · 23/32 matching positions, first difference at token 24

```text
 took out a watch from its waistcoat pocket. This surprised Alice because she had never seen a rabbit with a waistcoat pocket before.

Question: What did the White
```
