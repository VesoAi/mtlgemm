# Draft: ggml Metal 4 tensor-op contributions (llama.cpp)

Target repo: ggml-org/llama.cpp (Metal backend, tensor-API path from #16634).
Status of the landscape (checked 2026-07-14):

- **#17986** ("Input types must match cooperative tensor types", M5) — closed
  by **#18456**. The naive dtype-mismatch is already patched upstream.
- **ollama #15862 / #13460** — still open; ollama vendors an older ggml and
  macOS 26.3.1's stricter MPP header validation breaks their embedded shaders.
  Fix is "update vendored ggml past #18456" (comment-worthy, not PR-worthy).
- **lmstudio-bug-tracker #2040** — tensor API never *enables* on M5 in some
  distributions: a gating/capability-detection issue, not kernel math.
- **What upstream does NOT have**: a quantized path into the tensor ops.
  The Metal4 path runs f16/bf16 GEMMs; quantized weights (Q8_0, Q4_x) still go
  through classic simdgroup kernels. On M5 that leaves the neural
  accelerators idle for exactly the workloads people run locally.

## Proposed PR: "metal: dequantize-in-kernel path for tensor-op mat-mul (Q8_0)"

**Claim.** Route Q8_0 matmuls through `mpp::tensor_ops::matmul2d` by
dequantizing weight tiles into `threadgroup half` memory inside the kernel.
Measured on M5 (10-core GPU): **2.26 TFLOP/s** at 256×4096×4096 vs ~0.6
TFLOP/s for the classic simdgroup path on the same shapes (and ~0.1 TFLOP/s
CPU NEON). Prompt-processing-bound workloads (long context, RAG, agents) see
the benefit directly; token generation (matvec) is unaffected.

**Why threadgroup staging is the right structure (not just for quant):**
operands to `matmul2d` must have identical element types — the class of
static_assert failures behind #17986/#15862. Staging every weight tile
through `threadgroup half` makes operand types uniform *by construction*,
independent of storage dtype (bf16 checkpoints, quantized blocks, f32
scales). It composes: the same staging loop that converts dtype is where
dequantization happens for free.

**Sketch** (standalone, validated version in
https://<repo>/mtlgemm — adapt to ggml's kernel/arg conventions):

```metal
// C[M,N] += X[M,K] x dequant(W)[K,N]; W: Q8_0-style int8 [N,K] + per-row scale
kernel void kernel_mul_mm_q8_tensor(
        device const char  * W   [[buffer(0)]],
        device const float * Ws  [[buffer(1)]],
        device const half  * X   [[buffer(2)]],
        device       half  * C   [[buffer(3)]],
        constant    P      & p   [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  lid  [[thread_index_in_threadgroup]])
{
    threadgroup half Bt[64*32];
    auto tX = tensor<device const half, dextents<int,2>, tensor_inline>(X, dextents<int,2>(p.K, p.M));
    auto tC = tensor<device half, dextents<int,2>, tensor_inline>(C, dextents<int,2>(p.N, p.M));
    auto tB = tensor<threadgroup half, extents<int,32,64>, tensor_inline>(Bt, extents<int,32,64>());
    // NOTE: descriptor takes per-THREADGROUP tile sizes; K here is the chunk (64),
    // not the GEMM K. Whole-GEMM shapes fail with a misleading "Unsupported type".
    constexpr auto d = matmul2d_descriptor(32, 32, 64, false, false, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const uint n0 = tgid.x*32, m0 = tgid.y*32;
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        for (uint i = lid; i < 64*32; i += 128) {
            uint kk = i >> 5, nn = i & 31, gn = n0 + nn;
            Bt[i] = (half)((float)W[(ulong)gn*p.K + k0 + kk] * Ws[gn]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX.slice<64,32>((int)k0,(int)m0), tB, tC.slice<32,32>((int)n0,(int)m0));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
```

ggml integration points:
- `ggml-metal.m`: add pipeline + dispatch when
  `op == GGML_OP_MUL_MAT && src0->type == GGML_TYPE_Q8_0 && ne11 >= 32` and
  device supports tensor ops (same capability check as the f16 tensor path
  from #16634). Fall through to the existing simdgroup kernel otherwise.
- Block layout: ggml Q8_0 is 32-element blocks with per-block half scale, not
  per-row f32 — the staging loop indexes `block = (gn*K + k)/32` and reads the
  block scale; same structure, one extra multiply. (The standalone repo uses
  per-row scales; the tile-staging pattern is identical.)
- Q4_0/Q4_K follow the same recipe — only the unpack line in the staging loop
  changes. Suggest Q8_0 first for reviewability.

Validation plan (matches ggml conventions):
- `test-backend-ops -o MUL_MAT` dtype/shape sweep vs CPU backend
- end-to-end perplexity unchanged vs simdgroup path on a Q8_0 model
- benchmark table M ∈ {32,128,512}, K,N ∈ {2048,4096,8192} vs master

## Secondary contribution (docs/comment): descriptor semantics

A short comment block or docs note on the two traps (tile-size descriptor,
uniform operand dtypes) would have prevented #17986 and the week of ecosystem
breakage from 26.3.1. Can be folded into the PR above.

## Checklist before submitting

- [ ] rebase knowledge: read #18456 diff (their fix may already stage tiles —
      if so, the PR narrows to the quantized unpack in the staging loop)
- [ ] adapt kernel to ggml arg structs (`ggml_metal_kargs_mul_mm`) and Q8_0
      block layout; run test-backend-ops locally on M5
- [ ] measure against their current tensor f16 path (not just simdgroup) for
      an honest table
- [ ] CLA/DCO: llama.cpp uses MIT + DCO sign-off
