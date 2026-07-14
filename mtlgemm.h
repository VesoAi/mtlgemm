/* mtlgemm — quantized GEMM on Apple GPU Neural Accelerators (Metal 4 tensor ops).
 *
 * The missing int8 matmul primitive for Apple silicon: runtime-compiled (no
 * Xcode, no metallib), zero dependencies, C API. Weights stay int8 until the
 * last moment — dequantized tile-by-tile in threadgroup memory and fed to
 * mpp::tensor_ops::matmul2d on the M5's neural accelerators.
 *
 * Measured (M5, 10-core GPU, macOS 26.5):
 *   f16 GEMM                ~2.3 TFLOP/s
 *   int8 dequant-in-kernel  ~1.0-1.4 TFLOP/s   (vs ~0.1 TFLOP/s CPU NEON)
 *
 * Constraints (v0): M,N multiples of 32; K multiple of 64; all pointers must
 * come from mg_alloc() (unified memory, zero-copy CPU<->GPU).
 */
#ifndef MTLGEMM_H
#define MTLGEMM_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* 1 = neural-accelerator path ready; 0 = unavailable (no Metal 4 / compile fail;
 * the error is printed to stderr once). Safe to call repeatedly. */
int mg_init(void);

/* Device name, e.g. "Apple M5" (valid after mg_init). */
const char *mg_device_name(void);

/* Unified-memory allocation, visible to CPU and GPU at the same address.
 * Free with mg_free. */
void *mg_alloc(size_t n);
void  mg_free(void *p);

/* C[M,N] = A[M,K] @ B[K,N], all half (fp16), row-major. Returns 0 on success. */
int mg_gemm_f16(const void *A, const void *B, void *C, int M, int N, int K);

/* C[M,N] = X[M,K] @ dequant(W)^T
 * W: int8 [N,K] row-major with per-row f32 scales (llama.cpp Q8-style, one
 *    scale per output row). Dequantized to half inside the kernel, in
 *    threadgroup tiles — W never exists in half in device memory.
 * X: half [M,K].  C: half [M,N]. Returns 0 on success. */
int mg_gemm_i8(const int8_t *W, const float *row_scale, const void *X, void *C,
               int M, int N, int K);

#ifdef __cplusplus
}
#endif
#endif
