// The FP16 fallback after expert weights have been dequantized. Kept internal so the numerical
// regression exercises the same row slicing as Prefill, without loading a model.
#pragma once

#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/core/geometry.hpp"

namespace strata::prefill::detail {

// The routed expert's widths at the shape this build is compiled for (core/geometry.hpp's kCompiledGeometry):
// the gate/up product is 2 * n_ff wide, the SwiGLU output (the down product's input) n_ff.
constexpr int64_t FF = strata::core::kCompiledGeometry.n_ff;
constexpr int64_t GUW = 2 * FF;

template<class BeforeDown>
inline void fp16_expert(Gemm& gemm, const uint16_t* xs, const uint16_t* wgu, const uint16_t* wd,
                        float* gu, uint16_t* h, float* dm, int64_t offset, int64_t rows, int64_t width,
                        bool had_down, int had_block, const float* had_signs, void* stream,
                        BeforeDown before_down) {
    gemm.f16(xs + offset * width, wgu, gu + offset * GUW, rows, GUW, width);
    swiglu_interleaved(gu + offset * GUW, h + offset * FF, rows, stream);
    // Rotate in FP16 storage: the GEMM reads FP16 either way. This adds only the SwiGLU
    // store's rounding, rather than requiring a T*K*n_ff float buffer for the fallback.
    if (had_down)
        strata::kernels::hadamard_rows_f16(h + offset * FF, rows, FF, had_block, had_signs, stream);
    before_down();
    gemm.f16(h + offset * FF, wd, dm + offset * width, rows, width, FF);
}

}  // namespace strata::prefill::detail
