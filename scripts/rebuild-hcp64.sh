#!/bin/bash
# Incremental Strata rebuild from the existing gfx906 image: the wave64 persistent hyper-connection read
# (build/gfx906-hc-persist-w64.patch) + the kernel micro-benchmarks / parity tests, committed as a new tag.
set -eu
IMG=strata-gfx906:0.1.47-011c9e6
NEW=strata-gfx906:0.1.47-011c9e6-hcp64
docker rm -f strata-rebuild >/dev/null 2>&1 || true
docker create --name strata-rebuild $IMG sleep infinity >/dev/null
docker start strata-rebuild >/dev/null
docker cp /root/strata-ab/src/Strata/src/kernels/cuda/fused_gr.cu strata-rebuild:/src/src/kernels/cuda/fused_gr.cu
docker exec strata-rebuild bash -c "cd /src && /venv/bin/cmake -S . -B build-906 -DSTRATA_BUILD_TESTS=ON 2>&1 | tail -2 && nice -n 5 /venv/bin/ninja -C build-906 -j 8 strata hc_persist_parity fused_gr_bench q8_gemv_bench 2>&1 | tail -4"
docker exec strata-rebuild bash -c "ls -la /src/build-906/strata /src/build-906/hc_persist_parity /src/build-906/fused_gr_bench /src/build-906/q8_gemv_bench"
docker stop -t 2 strata-rebuild >/dev/null
docker commit -c 'CMD ["bash"]' strata-rebuild $NEW >/dev/null
docker rm strata-rebuild >/dev/null
docker images $NEW --format '{{.Repository}}:{{.Tag}} {{.Size}} {{.CreatedSince}}'
echo REBUILD_DONE
