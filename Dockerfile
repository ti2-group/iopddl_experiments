FROM ghcr.io/astral-sh/uv:0.8.22 AS uv
FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /experiments
COPY pyproject.toml uv.lock setup-wheel.sh ./
COPY lower_bounds/test_toulbar.py lower_bounds/
RUN UV_NO_CACHE=1 bash setup-wheel.sh
ENV PATH="/experiments/.venv-cpu/bin:${PATH}"
ENTRYPOINT ["/experiments/.venv-cpu/bin/iopddl"]
