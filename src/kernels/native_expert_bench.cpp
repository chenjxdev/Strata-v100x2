// src/kernels/native_expert_bench.cpp - the grouped native experts on real GGUF rows: one AMD layout against
// another, bit for bit, and each one's time.
//
//     build/native_expert_bench <shard1.gguf> <layer[,layer...]> <groups> <tokens per group> <ref mode> <mode> [iters]
//
// Modes are STRATA_EXP_MODE values.  A group is one expert (distinct blobs, ~2 MB each, so G >= 8 does not fit
// in L2); its entries read distinct tokens of an 8-token window.  The output must be bitwise equal to the
// reference mode's: the verify window's text depends on it.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace K = strata::kernels;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 7) {
        std::fprintf(stderr, "usage: native_expert_bench <shard1.gguf> <layer[,layer]> <groups> <tokens> <ref mode> <mode> [iters]\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    std::vector<int> layers;
    {
        std::stringstream ss(argv[2]);
        std::string t;
        while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str()));
    }
    const int G = std::atoi(argv[3]), T = std::atoi(argv[4]), mref = std::atoi(argv[5]), mode = std::atoi(argv[6]);
    const int iters = argc > 7 ? std::atoi(argv[7]) : 200;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || G < 1) { std::fprintf(stderr, "tokens 1..8, groups >= 1\n"); return 2; }
    // Flash-Next's expert geometry by default; STRATA_BENCH_N_EMBD / STRATA_BENCH_N_FF time another shape
    // (Qwen4-35B-A3B: 2048 / 512), on a GGUF whose experts have that shape.
    const int64_t H = std::getenv("STRATA_BENCH_N_EMBD") ? std::atoll(std::getenv("STRATA_BENCH_N_EMBD")) : 2560;
    const int64_t FF = std::getenv("STRATA_BENCH_N_FF") ? std::atoll(std::getenv("STRATA_BENCH_N_FF")) : 640;
    const int64_t FF_FULL = FF;
    int failures = 0;
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int l : layers) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, f, err)) {
            std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
        }
        cpu::NativeFmt ff;    // the full expert's geometry, for strides into the GGUF
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_FULL, ff, err)) {
            std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
        }
        const size_t dsz = f.bytes - f.down_off, dsz_full = ff.bytes - ff.down_off;
        const size_t drow = dsz / H, drow_full = dsz_full / H;
        std::vector<uint8_t> blobs((size_t) G * f.bytes);
        for (int g = 0; g < G; ++g) {
            const size_t E = (size_t) ((g * 37 + 5) % 256);
            uint8_t* b = blobs.data() + (size_t) g * f.bytes;
            std::memcpy(b, gguf.tensor_data(*t[0]) + E * ff.up_off, f.up_off);
            std::memcpy(b + f.up_off, gguf.tensor_data(*t[1]) + E * ff.up_off, f.up_off);
            for (int64_t r = 0; r < H; ++r)
                std::memcpy(b + f.down_off + r * drow, gguf.tensor_data(*t[2]) + E * dsz_full + r * drow_full, drow);
        }
        std::mt19937 rng(17 + l);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) NTOK * H);
        for (auto& v : x) v = nd(rng);
        const int NE = G * T;
        std::vector<unsigned long long> ptr(G);
        std::vector<int32_t> start(G + 1), dst(NE), tok(NE);
        const auto L = K::native_expert_layout(f.gu_type, f.d_type, H, FF);
        uint8_t* dblob;
        void *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc((void**) &dblob, blobs.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) NTOK * H / 32 * 36);
        cudaMalloc(&dscr, K::native_expert_scratch_bytes(NE, FF));
        cudaMalloc((void**) &dout, (size_t) NE * H * 4);
        cudaMalloc((void**) &dptr, (size_t) G * 8);
        cudaMalloc((void**) &dstart, (size_t) (G + 1) * 4);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, (size_t) NE * 4);
        cudaMalloc((void**) &dtok, (size_t) NE * 4);
        for (int g = 0; g < G; ++g) {
            ptr[g] = (unsigned long long) (dblob + (size_t) g * f.bytes);
            start[g] = g * T;
            for (int j = 0; j < T; ++j) {
                dst[g * T + j] = g * T + j;
                tok[g * T + j] = (g * 3 + j) % NTOK;
            }
        }
        start[G] = NE;
        cudaMemcpy(dblob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dptr, ptr.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, start.data(), (size_t) (G + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), (size_t) NE * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), (size_t) NE * 4, cudaMemcpyHostToDevice);
        K::quantize_q8_1_rows((const float*) dx, NTOK, H, dxq, s);
        auto run = [&](int m, int phase) {
            K::native_expert_set_mode(m, phase);
            K::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, s);
        };
        std::vector<float> ref((size_t) NE * H), got((size_t) NE * H);
        cudaMemsetAsync(dout, 0xff, got.size() * 4, s);
        run(mref, 0);
        cudaMemcpyAsync(ref.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemsetAsync(dout, 0xff, got.size() * 4, s);
        run(mode, 0);
        cudaMemcpyAsync(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("layer %d: CUDA error\n", l); return 1; }
        size_t ndiff = 0;
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            if (std::memcmp(&ref[i], &got[i], 4) != 0) {
                ++ndiff;
                worst = std::fmax(worst, std::fabs((double) ref[i] - got[i]) / (std::fabs((double) ref[i]) + 1e-6));
            }
        auto time = [&](int m, int phase) {
            for (int i = 0; i < 10; ++i) run(m, phase);
            cudaEventRecord(e0, s);
            for (int i = 0; i < iters; ++i) run(m, phase);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            return 1e3 * ms / iters;
        };
        const double gu_b = (double) G * 2 * f.up_off, d_b = (double) G * dsz;
        double us[2][3] = {{1e30, 1e30, 1e30}, {1e30, 1e30, 1e30}};
        for (int round = 0; round < 3; ++round)   // interleaved, the minimum: the clocks wander between runs
            for (int k = 0; k < 2; ++k)
                for (int p = 0; p < 3; ++p) us[k][p] = std::fmin(us[k][p], time(k ? mode : mref, p));
        {   // EXPDEC off / on (the fast expert-decode paths against the default kernels), same blobs, same phases
            K::native_expert_set_mode(0, 0);
            auto run_ex = [&](int on, int phase) {
                K::native_expert_set_expdec(on);
                K::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, s);
            };
            auto time_ex = [&](int on, int phase) {
                for (int i = 0; i < 10; ++i) run_ex(on, phase);
                cudaEventRecord(e0, s);
                for (int i = 0; i < iters; ++i) run_ex(on, phase);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                return 1e3 * ms / iters;
            };
            double ex[2][3] = {{1e30, 1e30, 1e30}, {1e30, 1e30, 1e30}};
            for (int round = 0; round < 3; ++round)
                for (int k = 0; k < 2; ++k)
                    for (int p = 0; p < 3; ++p) ex[k][p] = std::fmin(ex[k][p], time_ex(k, p));
            // bitwise: EXPDEC against the default kernels
            std::vector<float> a0(got.size()), a1(got.size());
            K::native_expert_set_expdec(0);
            run_ex(0, 0);
            cudaMemcpyAsync(a0.data(), dout, a0.size() * 4, cudaMemcpyDeviceToHost, s);
            K::native_expert_set_expdec(1);
            run_ex(1, 0);
            cudaMemcpyAsync(a1.data(), dout, a1.size() * 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            size_t ediff = 0;
            for (size_t i = 0; i < a0.size(); ++i) ediff += std::memcmp(&a0[i], &a1[i], 4) != 0;
            std::printf("          EXPDEC off: all %7.1f us  gu %7.1f us  down %6.1f us | on: all %7.1f us  gu %7.1f us  down %6.1f us"
                        "  (%.3fx) | %s\n", ex[0][0], ex[0][1], ex[0][2], ex[1][0], ex[1][1], ex[1][2], ex[0][0] / ex[1][0],
                        ediff ? "DIFFERS" : "bitwise equal");
            if (ediff) { std::printf("          %zu of %zu outputs differ\n", ediff, a0.size()); ++failures; }
            K::native_expert_set_expdec(1);
        }
        uint64_t fnv = 1469598103934665603ull;   // rolling output-byte checksum for cross-build comparison
        for (size_t i = 0; i < got.size() * 4; ++i) fnv = (fnv ^ reinterpret_cast<const uint8_t*>(got.data())[i]) * 1099511628211ull;
        std::printf("hash %016llx\n", (unsigned long long) fnv);
        std::printf("layer %2d %-7s/%-6s G %d T %d | mode %d: all %7.1f us  gu %7.1f us (%3.0f GB/s)  down %6.1f us (%3.0f GB/s)"
                    " | mode %d: all %7.1f us  gu %7.1f us (%3.0f GB/s)  down %6.1f us (%3.0f GB/s) | %s\n",
                    l, ggml_type_name((ggml_type) f.gu_type), ggml_type_name((ggml_type) f.d_type), G, T,
                    mref, us[0][0], us[0][1], gu_b / us[0][1] / 1e3, us[0][2], d_b / us[0][2] / 1e3,
                    mode, us[1][0], us[1][1], gu_b / us[1][1] / 1e3, us[1][2], d_b / us[1][2] / 1e3,
                    ndiff ? "DIFFERS" : "bitwise equal");
        if (ndiff) {
            std::printf("          %zu of %zu outputs differ, worst rel %.2e\n", ndiff, ref.size(), worst);
            ++failures;
        }
        {   // per-layer split: the whole expert against its two FF parts run one after the other on this card, in the
            // window's shape (G groups x T entries).  Two cards would take one part each, so compare one part with
            // the whole; the pair is what one card costs.
            K::native_expert_set_mode(8, 0);
            const K::ExpertFFPart hp0{0, 2}, hp1{1, 2};
            auto run_whole = [&]() {
                K::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, s);
            };
            auto run_parts = [&]() {
                K::native_expert_grouped_part(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, s, hp0);
                K::native_expert_grouped_part(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, s, hp1);
            };
            bool split_ok = true;
            {
                std::vector<float> sum((size_t) NE * H, 0.0f), p((size_t) NE * H);
                cudaMemsetAsync(dout, 0, sum.size() * 4, s);
                for (int part = 0; part < 2 && split_ok; ++part) {
                    const K::ExpertFFPart hp{part, 2};
                    split_ok = K::native_expert_grouped_part(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, s, hp);
                    cudaStreamSynchronize(s);
                    cudaMemcpy(p.data(), dout, p.size() * 4, cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < sum.size(); ++i) sum[i] += p[i];
                    cudaMemsetAsync(dout, 0, sum.size() * 4, s);
                }
                if (split_ok) {
                    double n = 0.0, d = 0.0;
                    for (size_t i = 0; i < sum.size(); ++i) { n += std::fabs((double) sum[i] - ref[i]); d += std::fabs((double) ref[i]); }
                    std::printf("          split parts vs whole: rel %.2e\n", n / (d + 1e-30));
                }
            }
            if (split_ok) {
                auto t = [&](auto&& f) {
                    for (int i = 0; i < 10; ++i) f();
                    cudaEventRecord(e0, s);
                    for (int i = 0; i < iters; ++i) f();
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    return 1e3 * ms / iters;
                };
                double whole = 1e30, parts = 1e30;
                for (int round = 0; round < 3; ++round) {
                    whole = std::fmin(whole, t(run_whole));
                    parts = std::fmin(parts, t(run_parts));
                }
                std::printf("          whole %7.1f us | two parts on one card %7.1f us (%.2fx) | one part on a card %7.1f us\n",
                            whole, parts, parts / whole, parts / 2.0);
            } else {
                std::printf("          split parts: this layout has no block-range path (skipped)\n");
            }
            K::native_expert_set_mode(-1, 0);
        }
        K::native_expert_set_mode(-1, 0);
        cudaFree(dblob); cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout); cudaFree(dptr);
        cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
    }
    std::printf("native_expert_bench: %d differing\n", failures);
    return failures ? 1 : 0;
}
