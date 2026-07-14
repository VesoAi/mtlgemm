# mtlgemm

Quantized matrix multiplication on the Apple GPU Neural Accelerators, using
Metal 4 tensor ops (`mpp::tensor_ops::matmul2d`). Single C header and one
Objective-C++ file. Shaders compile at runtime; no Xcode project, no metallib,
no dependencies.

Two operations:

- `mg_gemm_i8` — C[M,N] = X[M,K] × dequant(W)ᵀ. W is int8 [N,K] with per-row
  f32 scales. Tiles of W are dequantized to half in threadgroup memory inside
  the kernel; the weights are never materialized in half in device memory.
- `mg_gemm_f16` — C[M,N] = A[M,K] × B[K,N], half precision.

All buffers use unified memory (`mg_alloc`). The CPU and GPU see the same
address; there are no copies.

```c
#include "mtlgemm.h"

int8_t *W  = mg_alloc((size_t)N * K);      // weights [N,K], int8
float  *Ws = mg_alloc(N * sizeof(float));  // per-row scales
__fp16 *X  = mg_alloc((size_t)M * K * 2);  // activations [M,K]
__fp16 *C  = mg_alloc((size_t)M * N * 2);  // result [M,N]

mg_gemm_i8(W, Ws, X, C, M, N, K);
```

## Performance

Apple M5, 10-core GPU, macOS 26.5. Best of 5, verified against an f64 CPU
reference.

| operation | M × N × K | throughput | relative error |
|---|---|---|---|
| int8, dequant in kernel | 256 × 4096 × 4096 | 2.26 TFLOP/s | 1.2e-3 |
| f16 | 256 × 4096 × 4096 | 3.03 TFLOP/s | 1.1e-3 |
| f16 | 1024 × 4096 × 4096 | 3.08 TFLOP/s | 1.2e-3 |
| int8, MoE expert shape | 32 × 1024 × 2048 | 171 GFLOP/s | 8.5e-4 |

For comparison, the same int8 GEMM on the M5's CPU (10 cores, NEON
dot-product kernels) measures ~0.1 TFLOP/s.

## Build and test

```
make && ./bench
```

`bench` runs each shape against the CPU reference and reports throughput and
error. `mg_init()` returns 0 on machines without Metal 4; check it and fall
back.

## Notes on matmul2d

Three behaviors that are not documented and will cost you time:

**The descriptor takes threadgroup tile sizes, not the GEMM shape.**
`matmul2d_descriptor(32, 32, 64, ...)` describes one threadgroup's tile:
M-tile 32, N-tile 32, K-chunk 64. Cover M and N with the dispatch grid and
loop K with `mode::multiply_accumulate`. Passing the full GEMM shape fails at
pipeline creation with `"Unsupported type"` — the type is not the problem.

**Operand element types must match exactly.**
Mixing `bfloat` and `half` operands fails with
`"Input types must match cooperative tensor types"`. macOS 26.3.1 purged the
shader cache and exposed this across the ecosystem (llama.cpp #17986,
ollama #15862, whisper.cpp #3601). Staging tiles through threadgroup memory,
as `gemm_i8` does, makes the operand types uniform regardless of storage
format, and is where dequantization happens anyway.

**Runtime compilation works.**
Earlier Metal 4 examples state the MetalPerformancePrimitives headers are not
available to the runtime compiler. On macOS 26.x they are:
`newLibraryWithSource:` with `MTLLanguageVersion4_0` compiles
`#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>`.

## Constraints

- M and N must be multiples of 32; K a multiple of 64. Pad and zero-fill.
- Pointers passed to the GEMM calls must come from `mg_alloc`.
- Calls are synchronous, one command buffer each. If you need to batch many
  small GEMMs into one command buffer, encode them yourself; the kernels in
  `mtlgemm.mm` are self-contained.
- Requires macOS 26 or later on Apple silicon.

## Background

Extracted from an engine that runs 35B-class mixture-of-experts models on a
24 GB MacBook: experts stored int8 on disk, streamed into unified memory,
multiplied on the neural accelerators. The `upstream/` directory contains a
draft of the same technique adapted for ggml/llama.cpp's Q8_0 format.

MIT license.
