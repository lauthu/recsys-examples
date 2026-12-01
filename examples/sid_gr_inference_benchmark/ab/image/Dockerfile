FROM lmsysorg/sglang:v0.5.17 AS runtime
ENV UV_BREAK_SYSTEM_PACKAGES=1 UV_HTTP_TIMEOUT=120
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.revision="" \
      org.opencontainers.image.version="main-runtime-pyproject-a92f5a1ed2-cu131" \
      bench.source_mount="SGLang source is mounted and verified separately by the benchmark harness"
COPY requirements.txt /tmp/sglang-requirements.txt
RUN python3 -m pip install --upgrade uv
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system --upgrade --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 -r /tmp/sglang-requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system --no-deps flashinfer-cubin==0.7.4 --index-url https://flashinfer.ai/whl && uv pip install --system --no-deps flashinfer-jit-cache==0.7.4 --index-url https://flashinfer.ai/whl/cu130
RUN python3 -c "import torch, triton, flashinfer, quack, cutlass; print(torch.__version__, triton.__version__, flashinfer.__version__)"
ENTRYPOINT []
CMD ["bash"]
FROM runtime AS cublas134
LABEL org.opencontainers.image.version="main-runtime-pyproject-a92f5a1ed2-cu134"
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system --reinstall --no-deps nvidia-cublas==13.4.3.11
