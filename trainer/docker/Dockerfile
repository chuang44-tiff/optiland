# Run image for the GRPO trainer: stock vLLM 0.33.0 (torch 2.14 cu130, working FlashInfer JIT) + TRL/PEFT
# + this repo's optiland fork, gym and trainer. Build from the REPO ROOT:
#   docker build -f trainer/docker/Dockerfile -t optivibe-rl:dev .
FROM vllm/vllm-openai:v0.33.0
# keep the image's torch / transformers / vllm exactly as shipped
RUN python3 -m pip freeze | grep -iE '^(torch|transformers|vllm|numpy|triton|flashinfer[-a-z]*)==' > /opt/keep.txt
RUN python3 -m pip install --no-cache-dir -c /opt/keep.txt trl==1.19.0 peft==0.22.0 pytest \
      scipy pandas pyyaml matplotlib vtk tabulate "numba>=0.60.0" requests seaborn "typing-extensions>=4.1.0"
# optiland's own build needs git (versioningit), so the fork goes on PYTHONPATH instead of being pip-installed
COPY optiland /src/optiland
COPY gym /src/gym
COPY trainer /src/trainer
RUN python3 -m pip install --no-cache-dir --no-deps -c /opt/keep.txt /src/gym /src/trainer
ENV PYTHONPATH=/src
ENV VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRL_EXPERIMENTAL_SILENCE=1
WORKDIR /work
ENTRYPOINT []
