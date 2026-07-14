# mtlgemm

**Quantized GEMM on Apple GPU Neural Accelerators. One header, one file, no Xcode.**

The M5 generation of Apple silicon has dedicated matrix units inside each GPU
core ("Neural Accelerators"), reachable only through Metal 4's tensor ops
(`mpp::tensor_ops::matmul2d`). Almost nothing can program them today. This
library is the missing primitive: **int8-quantized matrix multiplication that
dequantizes inside the kernel** — weights never exist in half precision in
device memory — plus a plain f16 GEMM. C API, runtime shader compilation,
zero dependencies, zero copies (unified memory).

```c
#include "mtlgemm.h"

int8_t *W  = mg_alloc(N*K);        // your quantized weights [N,K] + per-row scales
float  *Ws = mg_alloc(N*4);
__fp16 *X  = mg_alloc(M*K*2);      // activations
__fp16 *C  = mg_alloc(M*N*2);      // result

mg_gemm_i8(W, Ws, X, C, M, N, K);  // dequant + matmul on the neural accelerators
```

## Measured (M5, 10-core GPU, macOS 26.5)

| op | shape | throughput | rel-err |
|---|---|---|---|
| int8 dequant-in-kernel | 256×4096×4096 | **2.26 TFLOP/s** | 1.2e-3 |
| f16 | 256×4096×4096 | **3.03 TFLOP/s** | 1.1e-3 |
| f16 | 1024×4096×4096 | 3.08 TFLOP/s | 1.2e-3 |
| int8, MoE-expert shape | 32×1024×2048 | 171 GFLOP/s | 8.5e-4 |

CPU reference (10-core NEON int8, same machine): ~0.1 TFLOP/s.

Born from running a 35B mixture-of-experts model on a 24 GB MacBook —
experts streamed from disk as int8, computed on the neural accelerators
([worklog](../colibri/WORKLOG.md)).

## The three undocumented traps (why your matmul2d doesn't compile)

Everything below cost hours to learn and is written down nowhere else.

**1. The descriptor takes per-threadgroup *tile* sizes, not your GEMM shape.**
`matmul2d_descriptor(32, 32, 64, ...)` means each threadgroup multiplies a
32×64 by 64×32 tile; you loop over K in chunks with
`mode::multiply_accumulate` and cover M,N with the dispatch grid. Passing your
full GEMM shape (e.g. `(32, 1024, 2048)`) fails with a **misleading
`"Unsupported type"` static_assert** — the type is fine, the tile is not.

**2. Operand dtypes must be identical — stage through threadgroup memory.**
Mixing `bfloat` and `half` operands trips
`"Input types must match cooperative tensor types"`
(see llama.cpp #17986, ollama #15862, whisper.cpp #3601 — macOS 26.3.1's
shader-cache purge exposed a whole ecosystem to this). The structural fix is
the pattern this library uses: convert/dequantize each tile into a
`threadgroup half` buffer first. Operands are then uniform *by construction*,
whatever the storage dtype — and you get quantized storage for free.

**3. Runtime compilation works — the folklore is stale.**
Early Metal 4 examples state the MPP headers aren't available to the runtime
shader compiler (JIT impossible, must precompile with Xcode). On macOS 26.x
the headers ship with the OS: `newLibraryWithSource:` with
`MTLLanguageVersion4_0` compiles `#include <MetalPerformancePrimitives/...>`
fine. This library has no build-time Metal dependency at all.

## Constraints (v0)

- M, N multiples of 32; K multiple of 64 (pad — the cost is negligible)
- All pointers must come from `mg_alloc` (unified, zero-copy)
- One synchronous command buffer per call (batch/async API planned)
- macOS 26+, Apple silicon (falls back cleanly: `mg_init()` returns 0)

## Build

```
make && ./bench
```

MIT. Extracted from the colibrì M5-port work; upstream fix drafts for
llama.cpp/ggml in `upstream/`.
