#!/bin/bash
# DeepSeek-V4.1-Flash-1017 (IndrasMirror XQ v2, 152 GB, + the checkpoint's Engram shards 47/48) on the MI50s with the
# strata-ab gfx906 port of Xolotl's engine (src/Xolotl-port, build-906/ds41_generate: dense half on ggml-hip, the routed
# experts through Strata's HIP compat layer; GPU 0 = dense + VRAM experts + DSpark, GPU 1 = remote expert card).
# Server: Xolotl's tools/v41/serve/serve_ds41.py (Strata's API server + DeepSeek tokenizer/template/DSML tool calls).
# Always under the watchdog:  /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-ds41.sh
# Stop vLLM / Strata first (GPUs and RAM: the arena takes --arena-gib of pinned RAM).  API on $PUBLISH (127.0.0.1:8161).
# Knobs: CFG (configs/), IMAGE, PUBLISH, EXTRA_DOCKER.  (This older server has no --no-api-key: no key unless --api-key.)
IMAGE=${IMAGE:-strata-gfx906:0.1.47-011c9e6}
CFG=${CFG:-ds41-1017-gfx906.json}
exec docker run --rm --name ds41 --label gfxjob=1 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 --ipc=host --shm-size 2g \
  -p "${PUBLISH:-127.0.0.1:8161}":8161 \
  -v /root/strata-ab/src/Xolotl-port:/xsrc -v /root/strata-ab/models:/models:ro \
  -v /root/strata-ab/configs:/cfg:ro -v /root/strata-ab/logs:/logs -w /xsrc \
  ${EXTRA_DOCKER:-} "$IMAGE" \
  python tools/v41/serve/serve_ds41.py --engine strata --config /cfg/"$CFG" --host 0.0.0.0 --port 8161
