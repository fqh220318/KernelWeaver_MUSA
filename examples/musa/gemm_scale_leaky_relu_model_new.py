"""KernelWeaver MUSA A-tier smoke fixture: scaled GEMM + LeakyReLU epilogue.

This is a deliberately small, hand-written device kernel used to exercise the
KernelWeaver MUSA evaluator chain (static audit -> compile -> correctness ->
timing).  It is a candidate submission for the public A-tier contract
``gemm_scale_leaky_relu_a_v0``; it is not an optimized implementation.

Compilation goes through the evaluation repo's neutral
``kernelbench.musa_extension.load_inline`` (mcc + MUSAExtension).  The CUDA-only
``torch.utils.cpp_extension.load_inline`` is never imported.
"""

import torch
import torch.nn as nn

from kernelbench.musa_extension import load_inline


MUSA_CPP_SRC = r"""
#include <torch/extension.h>

// Declared here because the combined .mu translation unit sees this source
// before MUSA_CU_SRC. Keep one declaration per exported wrapper.
torch::Tensor gemm_epilogue(torch::Tensor x, torch::Tensor w, torch::Tensor b,
                            double multiplier, double slope);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_epilogue", &gemm_epilogue, "gemm_epilogue");
}
"""

MUSA_CU_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>

// One thread per output element. M=64, N=128, K=256 in the public smoke case,
// so the simple contraction is fast enough for an evaluator path check.
__global__ void gemm_epilogue_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     const float* __restrict__ b,
                                     float* __restrict__ out,
                                     int M, int N, int K,
                                     float multiplier, float slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) {
        return;
    }
    int m = idx / N;
    int n = idx % N;
    const float* xrow = x + (long)m * K;
    const float* wrow = w + (long)n * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += xrow[k] * wrow[k];
    }
    float value = (acc + b[n]) * multiplier;
    out[idx] = value >= 0.0f ? value : value * slope;
}

torch::Tensor gemm_epilogue(torch::Tensor x, torch::Tensor w, torch::Tensor b,
                            double multiplier, double slope) {
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(w.is_contiguous(), "w must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "x and w must be 2-D");
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    int N = static_cast<int>(w.size(0));
    TORCH_CHECK(w.size(1) == K, "weight inner dimension must match x");
    auto out = torch::empty({M, N}, x.options());
    int total = M * N;
    int block = 256;
    int grid = (total + block - 1) / block;
    gemm_epilogue_kernel<<<grid, block>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
        out.data_ptr<float>(), M, N, K,
        static_cast<float>(multiplier), static_cast<float>(slope));
    musaError_t error = musaGetLastError();
    TORCH_CHECK(error == musaSuccess, "MUSA kernel launch failed: ", musaGetErrorString(error));
    return out;
}
"""

_EXTENSION = None


def _exported_functions(source: str) -> list:
    names = []
    marker = "m.def("
    for line in source.splitlines():
        if marker not in line:
            continue
        rest = line.split(marker, 1)[1].lstrip()
        if not rest or rest[0] not in ('"', "'"):
            continue
        quote = rest[0]
        end = rest.find(quote, 1)
        if end > 1:
            names.append(rest[1:end])
    return list(dict.fromkeys(names))


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        functions = _exported_functions(MUSA_CPP_SRC)
        if not functions:
            raise RuntimeError("MUSA_CPP_SRC exports no m.def function")
        _EXTENSION = load_inline(
            name="kw_musa_gemm_epilogue",
            cpp_sources=MUSA_CPP_SRC,
            cuda_sources=MUSA_CU_SRC,
            functions=functions,
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        # Construction order must match problem.py:Model so the evaluator's
        # seeded state is identical for the reference and the candidate.
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = float(multiplier)
        self.negative_slope = float(negative_slope)

    def forward(self, x):
        extension = _get_extension()
        return extension.gemm_epilogue(
            x, self.gemm.weight, self.gemm.bias, self.multiplier, self.negative_slope
        )
