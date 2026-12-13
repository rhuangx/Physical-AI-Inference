"""Classify GPU kernels by name into two op classes, matmul and vector, for every post.

    matmul  matrix multiplies: GEMMs and convolutions run as GEMMs (cuBLAS, cuBLASLt, CUTLASS, cuDNN implicit-GEMM
            and xmma kernels), fused attention (FlashAttention, SDPA), and the BLAS matrix-vector and dot kernels
    vector  everything else that computes: elementwise ops, activations, LayerNorm/RMSNorm/BatchNorm, softmax outside
            fused attention, reductions, depthwise convolutions, squeeze-excite, FiLM, argmax, copies, transposes,
            indexing and layout changes

Idle time is not a kernel class: it is wall time with no kernel running, I = T - K (see idle_ms below).

The table is ordered and the first matching rule wins. A kernel that matches no rule raises UnknownKernel with every
unmatched name, so a new kernel family is added here on purpose instead of falling into a guess.

Known exceptions (matmul by what they compute, but they do not use Tensor Cores, so Nsight Compute shows ~0 tensor
pipe activity for them): ampere_sgemm_* (FP32 SIMT GEMM, picked by cuBLAS for some FP32 shapes), gemvx/gemv2T
(matrix-vector, decode at batch 1) and dot_kernel/reduce_1Block_kernel (cuBLAS dot product).

Spot-check against hardware counters with Nsight Compute (ncu.py runs this):
    Ada (RTX 4090):                sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active
    Blackwell (Thor):              sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active
                                   (confirm the name with `ncu --query-metrics --chip <chip>` before relying on it)
Tensor-Core matmul kernels should show clearly nonzero values, vector kernels ~0.

CLI: classify every kernel in saved timelines and print the time per class (exits nonzero on an unknown kernel):
    python profiling/common/op_class.py results/*/*/timeline/timeline-*.json
"""

import gzip
import json
import re
import sys
from collections import defaultdict

CLASSES = ("matmul", "vector")

# (regex, class, what it is). Searched case-sensitively anywhere in the demangled kernel name. First match wins.
RULES = [
    # vector kernels whose names would otherwise match a matmul rule below
    (r"conv_depthwise", "vector", "PyTorch depthwise convolution (CUDA cores, one channel per filter)"),
    (r"cudnn::bn_fw|bn_fw_inf", "vector", "cuDNN BatchNorm, inference"),
    (r"nchwToNhwc|nhwcToNchw|kern_precompute_indices|computeOffsetsKernel", "vector",
     "cuDNN layout transforms and index setup around a convolution"),
    # matmul
    (r"flash_fwd|flash_bwd|fmha|efficient_attention|flash_attn", "matmul", "fused attention (FlashAttention, SDPA)"),
    (r"xmma|implicit_gemm|implicit_convolve|precomputed_convolve|scudnn", "matmul",
     "cuDNN convolution run as an implicit GEMM"),
    (r"sgemm", "matmul", "FP32 SIMT GEMM (no Tensor Cores, see exceptions)"),
    (r"s16816gemm|s1688gemm|h16816gemm|hmma|tensorop", "matmul", "Tensor Core GEMM (cuBLAS, CUTLASS)"),
    (r"cutlass|nvjet|cublasLt|splitKreduce|gemmk1|gemmSN|gemm", "matmul",
     "other cuBLAS / cuBLASLt / CUTLASS GEMM kernels, including split-K reductions and Blackwell nvjet kernels"),
    (r"gemv|dot_kernel|reduce_1Block_kernel", "matmul", "cuBLAS matrix-vector and dot product (no Tensor Cores)"),
    # vector
    (r"^(void )?at::native::|^(void )?\(anonymous namespace\)::", "vector",
     "PyTorch ATen kernels: elementwise, norms, softmax, reductions, copies, indexing, sampling"),
    (r"^(void )?memcpy(32)?_post", "vector", "cuBLAS copy kernels"),
    (r"^(void )?at_cuda_detail::cub::", "vector", "CUB select, scan and reduce kernels PyTorch uses for indexing (nonzero, masked select)"),
    (r"^triton_tem_fused.*(mm|convolution)", "matmul", "torch.compile (Inductor) matmul and convolution templates"),
    (r"^triton_(red|poi|per|tem)_", "vector", "torch.compile (Inductor) fused elementwise ops, reductions and norms"),
    (r"_bmm_outer_product_kernel", "matmul", "PyTorch batched outer product"),
    (r"memset32|nhwcAddPaddingKernel|convertTensor_kernel|xxtrf4_set_info_ker", "vector",
     "small fill, padding, layout and solver-status kernels"),
    (r"sdpa.*fprop|sdpa.*flash", "matmul", "cuDNN fused attention (SDPA)"),
    (r"trsm_batch|getrf|laswp|ipiv_|create_pivot", "vector", "cuSOLVER and cuBLAS small LU solves and pivoting"),
    (r"^(void )?transformer_engine::", "vector", "Transformer Engine norms, RoPE and other elementwise kernels"),
    (r"tensorTransformGeneric|compute_cuda_kernel|kernelHistogram1D", "vector", "layout transforms and small helper kernels"),
]
_COMPILED = [(re.compile(p), c, d) for p, c, d in RULES]


class UnknownKernel(ValueError):
    pass


def classify(name):
    """'matmul' or 'vector'. Raises UnknownKernel if no rule matches."""
    for rx, cls, _ in _COMPILED:
        if rx.search(name):
            return cls
    raise UnknownKernel(f"no op-class rule matches kernel: {name!r}")


def classify_all(names):
    """[class] for every name. Collects every unmatched name, prints them, then raises."""
    out, unknown = [], []
    for n in names:
        try:
            out.append(classify(n))
        except UnknownKernel:
            unknown.append(n)
            out.append(None)
    if unknown:
        for n in sorted(set(unknown)):
            print(f"UNKNOWN KERNEL: {n}", file=sys.stderr)
        raise UnknownKernel(f"{len(set(unknown))} kernel names match no rule in profiling/common/op_class.py")
    return out


def busy_union_us(intervals):
    """Total time covered by at least one kernel (the union of [start, start + dur] intervals), in microseconds."""
    total, end = 0.0, None
    start0 = None
    for s, d in sorted(intervals):
        e = s + d
        if end is None or s > end:
            if end is not None:
                total += end - start0
            start0, end = s, e
        else:
            end = max(end, e)
    if end is not None:
        total += end - start0
    return total


def split_step(rows, step_ms):
    """Time per op class and idle for one step from timeline rows [start_us, dur_us, type, flops, bytes, name].
    K is the union of kernel intervals, T the unprofiled step time (step_ms), idle I = T - K (floored at 0).
    Overlapping kernels are attributed by duration, scaled so the classes add up to K."""
    classes = classify_all([r[5] for r in rows])
    k_us = busy_union_us([(r[0], r[1]) for r in rows])
    raw = defaultdict(float)
    for r, c in zip(rows, classes):
        raw[c] += r[1]
    scale = k_us / sum(raw.values()) if raw else 0
    t_us = step_ms * 1e3
    out = {c: raw[c] * scale / 1e3 for c in CLASSES}
    out["idle"] = max(t_us - k_us, 0.0) / 1e3
    out["busy_ms"], out["step_ms"] = k_us / 1e3, step_ms
    out["kernels"] = len(rows)
    return out


def main(paths):
    status = 0
    for path in paths:
        d = json.loads(gzip.open(path).read() if path.endswith(".gz") else open(path).read())
        rows = d["kernels"]
        try:
            classes = classify_all([r[5] for r in rows])
        except UnknownKernel as e:
            print(f"{path}: {e}", file=sys.stderr)
            status = 1
            continue
        t = defaultdict(float)
        for r, c in zip(rows, classes):
            t[c] += r[1]
        tot = sum(t.values())
        print(f"{path}: {len(rows)} kernels, " + ", ".join(f"{c} {100 * t[c] / tot:.1f}%" for c in CLASSES))
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
