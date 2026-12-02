FROM docker.io/vllm/vllm-openai:v0.30.0@sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90
WORKDIR /opt/mendset
COPY mendset/ mendset/
COPY ghostserve/ ghostserve/
COPY harness/drill/rank_memory/benchmark.py harness/drill/rank_memory/benchmark.py
COPY LICENSE NOTICE ./
COPY deploy/launch.sh ./
ENV PYTHONPATH=/opt/mendset VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ALLREDUCE_USE_FLASHINFER=0
ENTRYPOINT ["bash", "/opt/mendset/launch.sh"]
CMD ["serve"]

