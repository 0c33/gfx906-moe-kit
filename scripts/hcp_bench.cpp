// hcp_bench.cpp - the verifier's hyper-connection read on one card: the default multi read (fused_gr_read_multi) against the
// persistent read (fused_gr_read_persist, STRATA_HC_PERSIST=1), T = 1..4 tokens, weights rotated over SETS copies (each
// 13 MB set is larger than the MI50's 4 MB L2, so every read comes from HBM as a layer's does in the engine).
// Build in the hcp64 image: hipcc -O2 --offload-arch=gfx906 -I/src/include -DSTRATA_USE_HIP ... (see hcp_bench.sh)
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 400;
    constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, SETS = 8;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    std::vector<float> R((size_t) 8 * D), bo((size_t) 8 * N), inj((size_t) 8 * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    uint16_t *dwd[SETS], *dwu[SETS], *dwi[SETS];
    for (int s = 0; s < SETS; ++s) {
        cudaMalloc((void**) &dwd[s], wd.size() * 2); cudaMemcpy(dwd[s], wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc((void**) &dwu[s], wu.size() * 2); cudaMemcpy(dwu[s], wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc((void**) &dwi[s], wi.size() * 2); cudaMemcpy(dwi[s], wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    }
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    cudaMalloc((void**) &dR, R.size() * 4); cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc((void**) &dbo, bo.size() * 4); cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc((void**) &dinj, inj.size() * 4); cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc((void**) &dwn, wn.size() * 4); cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc((void**) &dxn, (size_t) 8 * D * 4); cudaMalloc((void**) &dlo, (size_t) 8 * LR * 4);
    cudaMalloc((void**) &drs, (size_t) 8 * HC * 4); cudaMalloc((void**) &dio, (size_t) 8 * HC * 4);
    cudaMalloc((void**) &dmix, (size_t) 8 * N * 4);
    k::fused_gr_persist_init();
    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int T = 1; T <= 4; ++T) {
        float ms[2] = {0, 0};
        bool persist_ran = true;
        for (int which = 0; which < 2; ++which) {
            for (int rep = -20; rep < iters; ++rep) {   // 20 warm-up reads
                const int s = (rep + 1000) % SETS;
                k::FusedGrArgs a[k::kFusedGrMaxT];
                for (int t = 0; t < T; ++t) {
                    a[t] = k::FusedGrArgs{};
                    a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
                    a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                    a[t].w_norm = dwn; a[t].w_down = dwd[s]; a[t].w_up = dwu[s]; a[t].w_inject = dwi[s]; a[t].eps = 1e-6f;
                    a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
                    a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
                }
                if (rep == 0) cudaEventRecord(e0, st);
                if (which == 0) k::fused_gr_read_multi(a, T, dxn, st);
                else if (!k::fused_gr_read_persist(a, T, st)) { persist_ran = false; break; }
            }
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            if (which == 1 && !persist_ran) { ms[1] = -1; break; }
            cudaEventElapsedTime(&ms[which], e0, e1);
        }
        const double us0 = 1000.0 * ms[0] / iters, us1 = ms[1] < 0 ? -1 : 1000.0 * ms[1] / iters;
        const double mb = (wd.size() + wu.size() + wi.size()) * 2 / 1e6;
        std::printf("T=%d  default %.1f us (%.0f GB/s)   persistent %s%.1f us (%.0f GB/s)   x%.2f\n", T, us0, mb * 1e3 / us0,
                    us1 < 0 ? "DID NOT RUN " : "", us1, us1 > 0 ? mb * 1e3 / us1 : 0.0, us1 > 0 ? us0 / us1 : 0.0);
    }
    return 0;
}
