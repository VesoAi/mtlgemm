/* mtlgemm — quantized GEMM on the Apple GPU Neural Accelerators.
 *
 * Metal 4 tensor ops (mpp::tensor_ops::matmul2d), compiled at runtime.
 * int8 weights are dequantized tile-by-tile in threadgroup memory inside the
 * kernel. All buffers are unified memory; see README for constraints and
 * measured throughput.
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
