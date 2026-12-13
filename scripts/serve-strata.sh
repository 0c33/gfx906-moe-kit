#!/bin/bash
# Strata (Qwen3.8-Flash-Next) on both MI50s: serve/server.py with a config, in Docker (API on $PUBLISH, default
# 127.0.0.1:8080). Always under the watchdog (the container carries gfxjob=1, so a trip kills it):
#   /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-strata.sh
# (No --ulimit memlock=-1: the unprivileged LXC caps memlock at 8 MiB; ROCm pins through KFD, not mlock.)
# Knobs: IMAGE, CFG (file in configs/), PUBLISH, EXTRA_DOCKER (e.g. "-e STRATA_PREFILL_TIMING=1"), EXTRA_SERVER.
# vLLM must be stopped first (systemctl stop vllm-qwen38): the two cannot share the GPUs or the RAM.
IMAGE=${IMAGE:-strata-gfx906:0.1.47-011c9e6}
CFG=${CFG:-strata-iq3s-2gpu-final-v2.json}   # v2 = night final + --spec 2 (2026-10-22: 40.9 tok/s at 4k)
PUBLISH=${PUBLISH:-127.0.0.1:8080}
exec docker run --rm --name strata-ab --label gfxjob=1 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 \
  --ipc=host --shm-size 2g \
  -p "$PUBLISH":8080 \
  -v /root/strata-ab/models:/models:ro -v /root/strata-ab/data:/data \
  -v /root/strata-ab/configs:/cfg:ro -v /root/strata-ab/logs:/logs \
  ${EXTRA_DOCKER:-} "$IMAGE" \
  python -m serve.server --engine strata --config /cfg/"$CFG" --host 0.0.0.0 --port 8080 --no-api-key ${EXTRA_SERVER:-}
