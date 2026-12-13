# Big MoE models on 2x AMD MI50 / Radeon VII / Radeon Pro VII (gfx906)

Measured recipes, patches and a benchmark harness for running two large mixture-of-experts models on two 16 GB gfx906
cards (wave64, no matrix cores) with Docker and the community ROCm 7.14 gfx906 images:

- **Qwen3.8-Flash-Next 125B** (GSQ-RCO IQ3_S) on [Strata](https://github.com/Niko1221/Strata): **~41 tok/s decode at 4k**,
  38 at 32k, 35.5 at 128k; prompt reading 320-380 tok/s; 5/5 coding-agent tasks (opencode).
- **DeepSeek-V4.1-Flash-1017** (XQ v2 GGUF + Engram) on [Xolotl](https://github.com/Indras-Mirror/Xolotl)'s engine,
  which has no AMD path upstream: **ported to gfx906** here; ~7 tok/s decode, ~39 tok/s prompt reading.

Box: 2x Radeon Pro VII 16 GB (PCIe 3.0 x16, no P2P), Xeon E5-2680 v4 (12 cores of the GPUs' socket), 62.5 GiB RAM, NVMe,
**75 W power cap per card**, ROCm 7.14 (mixa3607/ML-gfx906 images). Every number comes from a logged run.

## 1. Qwen3.8-Flash-Next on Strata (gfx906 build)

Build (Strata main 011c9e60, engine 0.1.47; ~10 min):

```sh
git clone https://github.com/Niko1221/Strata && cd Strata && git checkout 011c9e60
docker build -f /path/to/docker/Dockerfile.strata-gfx906 -t strata-gfx906:0.1.47 .
```

Run: `scripts/serve-strata.sh` with `configs/strata-iq3s-2gpu-final-v2.json` (layer split 27, `--pipeline-windows 2
--trim-stage-weights`, int8 KV with 32k cells resident, MTP drafter, **`--spec 2`**). The IQ3_S experts (~50 GB) live
in pinned RAM, so the model needs ~55 GB of free RAM.

### What made the difference (4k context, greedy, 256 tokens, median of 5-10 runs)

| Setting | decode tok/s |
|---|---:|
| `--spec 4` (setup's default), request without `presence_penalty` -> serial loop | 35.7-37.3 |
| `--spec 4`, plain greedy (two-card pipeline on) | 36.4 |
| `--spec 3` | 38.8-39.4 |
| **`--spec 2`** | **40.1-41.2** (32k: 37.8) |
| `--spec 2` + the IQ3_XXS file (mostly 2-bit experts) | 42.5 |

1. **Send `presence_penalty: 0`** (or set `"sampling": {"presence_penalty": 0}` in the config) for non-thinking requests.
   Strata's server fills missing sampling fields from the model card (Qwen3.8 instruct: `presence_penalty 1.5`), and any
   penalty makes the engine decode serially - the two-card pipeline (`--pipeline-windows 2`) is then off. Thinking-mode
   requests have no penalty in the card. Benchmarks that only send `temperature: 0` are measuring the serial loop.
2. **`--spec 2` on two gfx906 cards.** The pipeline runs window K+1 on card 0 while card 1 verifies window K, on the guess
   that K is accepted whole; with fewer drafts that guess holds more often (60% at spec 2, ~40% at 3, ~25% at 4).
   Coding-agent wall time went from 689 s to 492 s for the same five tasks.
3. Measured and **not** helpful here: drafter on card 0 (`STRATA_MTP_STAGE0=1`: -16%), `STRATA_HC_Q8=1` (no change), the
   gfx1151 exact decode switch set (-7%), layer split 25 or 29 instead of 27, speculation gate 0.5, ROCm 10.1 + max-ilp.

### New gfx906 kernel path: persistent hyper-connection read

`patches/strata-011c9e60-gfx906-hc-persist-w64.patch` lets gfx906 use Strata's one-kernel hyper-connection read
(`STRATA_HC_PERSIST=1`), which refused every card without 32-lane waves. All lane groups it reduces over are narrower
than a wave (32-lane sums, 16-lane dots, thread pairs), so it is correct on wave64 as written; its start-up check still
compares it against the default read and tests residency. On an MI50: `hc_persist_parity` PASS for 1-8 tokens (max
relative difference 3.1e-7, deterministic, 80 blocks resident on 60 CUs); `scripts/hcp_bench.cpp` (weights from HBM):

| tokens | default read | persistent read |
|---:|---:|---:|
| 1 | 57.6 us | 55.3 us |
| 2 | 77.3 us | 69.9 us |
| 3 | 91.9 us | 76.5 us (x1.20) |
| 4 | 105.9 us | 87.6 us (x1.21) |

End to end that is ~3-4% of a decode window, within run-to-run noise - an opt-in (`scripts/rebuild-hcp64.sh` builds it
incrementally from the image above, plus the kernel tests). Both reads still run at 140-240 GB/s against a ~16 us
bandwidth floor; launch overhead is not the problem (an extra empty graph node costs ~1-3 us), the small kernels' own
latency at 2-3 tokens is.

## 2. DeepSeek-V4.1-Flash-1017 on gfx906 (Xolotl's engine, ported)

Xolotl's `ds41_generate` runs the dense half on ggml and the routed experts on Strata's kernels, CUDA only. The port:

- `patches/xolotl-d4f6506-gfx906-port.patch` (on Xolotl d4f6506): a `STRATA_GGML_HIP` CMake option (ggml-hip with HIP
  graphs as the dense backend; `GGML_STATIC` off), `ds41_transcode.cu` compiled as HIP, five CUDA names + a profiler
  header for the HIP compat layer, `GGML_USE_HIP` for the w4a4 MMQ target, an engine wrapper script, and the fix that
  made the first prompt work: Strata's MMQ copy must get `GGML_CUDA_USE_GRAPHS` when ggml-hip builds with
  `GGML_HIP_GRAPHS`, or the two disagree on `ggml_backend_cuda_context`'s layout and the heap is corrupted
  (`malloc(): invalid size`).
- `patches/xolotl-gfx906-argsort-after-xolotl-ggml.patch`: Xolotl's top-k warp kernel (from `xolotl-ggml.patch`) uses a
  3-argument `__shfl_xor_sync`; give it width 32 (two 32-lane warps per wave64).
- Configure with `-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_GGML_HIP=ON -DSTRATA_DENSE=OFF
  -DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON` and build `ds41_generate` inside the Strata image above. The two
  `DSV41` ops (Xolotl's fused activation rounding and hyper-connection mix) halve the dense half's time on gfx906.
- Parity tests pass on the MI50s: `ptq1_0_cuda_test` (ternary dequant bit-exact), `test_ds41_transcode` (bit-exact).

Layout on 2x 16 GB + 62.5 GiB RAM (`configs/ds41-1017-gfx906.json`, `scripts/serve-ds41.sh`): card 0 = dense half (Q8_0
re-quantized to Q6_K at load) + DSpark drafter + ~600 experts; card 1 = 1,648 experts as a remote tier; 4,617 experts in a
40 GiB pinned RAM arena; the rest read from NVMe; Engram rows read in place from the checkpoint's shards 47/48.

| | before the fused ops | with them |
|---|---:|---:|
| decode after a 4k prompt | 2.8-4.4 tok/s | **7.2 tok/s** |
| prompt reading | 31 tok/s | 39 tok/s |
| pass (2.1 tokens) | 0.5-0.76 s | 0.27-0.29 s (dense 100 ms, expert tier 150-170 ms) |

The ceiling is PCIe 3.0: ~66 experts per token exist only in the RAM arena (~570 MB per token over the bus). A larger
arena only cut NVMe reads; computing half of those experts on this Xeon's CPU pool was slower than PCIe (4.9 tok/s).

## 3. Harness

`bench/abbench.py` (engine-agnostic OpenAI client: decode after an N-token prompt, cold prefill with a nonce, segmented
reads with cool-downs, per-second GPU sensor log with an abort temperature, `presence_penalty` via `PP`, a hash of every
greedy answer), `bench/needle.py`, `bench/smoke.py`, `bench/summarize.py`. Paths in the scripts are this box's; adjust.

## 4. More gfx906 ports (patches)

- `patches/xolotl-9f693fd-gfx906-port.patch`: the same Xolotl gfx906 port rebased on Xolotl 9f693fd (2026-10-25).
- `patches/avalon-ad2c6e75-gfx906-port.patch`: Avalon (a ggml-based Qwen3.8-Flash-Next engine written for RDNA3)
  on gfx906: wave64-safe FWHT kernels and an mmvq guard. It builds and runs on MI50; it was not tuned further.
- `patches/llama.cpp-44d50873-looped-arch-offload.patch`: llama.cpp support for looped architectures (one physical
  layer reused by several cache slots) when it splits and offloads layers, so each slot runs on the device that holds
  its weights. Written as a GPU reference for the looped-Qwen work on gfx906.

Later Strata work for gfx906 (k14 kernels, disk KV parking, Flash Next, Inkling-2-Mini, Hy4-Flash) lives in
[0c33/mi50-strata](https://github.com/0c33/mi50-strata).

## Credits

Strata: Niko1221 and the Strata contributors (MIT). Xolotl: Indras-Mirror (MIT, a Strata fork). ROCm gfx906 images:
mixa3607/ML-gfx906. Models: ISTA-DASLab (Qwen3.8-Flash-Next GSQ-RCO), IndrasMirror (DeepSeek-V4.1-Flash-1017 XQ).
