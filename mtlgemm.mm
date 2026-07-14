/* mtlgemm.mm — implementation. See mtlgemm.h.
 *
 * Extracted from the colibri M5-port fusion work (om_metal.mm). The three
 * undocumented traps this file encodes:
 *  1. matmul2d_descriptor takes per-THREADGROUP tile sizes (e.g. 32,32) with
 *     K = dynamic_length_v<int> or a static K-chunk — passing whole-GEMM shapes
 *     produces a misleading "Unsupported type" static_assert.
 *  2. Operand dtypes must be identical. Staging tiles through threadgroup
 *     memory (dequant/convert there) makes the operand types uniform by
 *     construction — immune to the bf16/half mismatch class of failures
 *     (llama.cpp #17986, ollama #15862).
 *  3. Runtime compilation works: macOS 26.x ships the MPP headers to the
 *     runtime shader compiler. No Xcode, no metallib needed.
 */
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "mtlgemm.h"

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;
static id<MTLComputePipelineState> g_psF16, g_psI8;
static char g_name[128];

/* registry: mg_alloc pointer -> MTLBuffer (unified memory: same address) */
typedef struct { void *p; size_t n; id<MTLBuffer> buf; } Reg;
static Reg *g_reg; static int g_nreg, g_capreg;

void *mg_alloc(size_t n) {
    if (!g_dev && !mg_init()) return NULL;
    n = (n + 63) & ~(size_t)63;
    id<MTLBuffer> b = [g_dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) return NULL;
    if (g_nreg == g_capreg) { g_capreg = g_capreg ? g_capreg*2 : 64; g_reg = (Reg*)realloc(g_reg, g_capreg*sizeof(Reg)); }
    g_reg[g_nreg++] = (Reg){b.contents, n, b};
    return b.contents;
}
void mg_free(void *p) {
    for (int i = 0; i < g_nreg; i++) if (g_reg[i].p == p) {
        g_reg[i].buf = nil; g_reg[i] = g_reg[--g_nreg]; return;
    }
}
static bool reg_find(const void *p, id<MTLBuffer> *buf, size_t *off) {
    for (int i = 0; i < g_nreg; i++) {
        const char *b = (const char*)g_reg[i].p;
        if ((const char*)p >= b && (const char*)p < b + g_reg[i].n) {
            *buf = g_reg[i].buf; *off = (const char*)p - b; return true;
        }
    }
    return false;
}

static NSString *kSrc = @R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct P { uint K; uint N; uint M; };

/* C[M,N] += A[M,K] x B[K,N], all half device tensors.
 * Descriptor = 32x32 TILE, static K-chunk 64, accumulate over the K loop. */
kernel void gemm_f16(device half *A [[buffer(0)]],
                     device half *B [[buffer(1)]],
                     device half *C [[buffer(2)]],
                     constant P  &p [[buffer(3)]],
                     uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint K = p.K, N = p.N, M = p.M;
    auto tA = tensor<device half, dextents<int32_t,2>, tensor_inline>(A, dextents<int32_t,2>((int)K, (int)M));
    auto tB = tensor<device half, dextents<int32_t,2>, tensor_inline>(B, dextents<int32_t,2>((int)N, (int)K));
    auto tC = tensor<device half, dextents<int32_t,2>, tensor_inline>(C, dextents<int32_t,2>((int)N, (int)M));
    constexpr auto d = matmul2d_descriptor(32, 32, 64, false, false, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const uint n0 = tgid.x*32, m0 = tgid.y*32;
    for (uint k0 = 0; k0 < K; k0 += 64) {
        auto mA = tA.slice<64,32>((int)k0, (int)m0);
        auto mB = tB.slice<32,64>((int)n0, (int)k0);
        auto mC = tC.slice<32,32>((int)n0, (int)m0);
        op.run(mA, mB, mC);
    }
}

/* C[M,N] += X[M,K] x dequant(W)[K,N]
 * W int8 [N,K] row-major + per-row scale. Each K-chunk of W is dequantized
 * into a threadgroup half tile, so matmul2d always sees uniform half operands
 * regardless of the storage dtype. */
kernel void gemm_i8(device const char  *W  [[buffer(0)]],
                    device const float *Ws [[buffer(1)]],
                    device half        *X  [[buffer(2)]],
                    device half        *C  [[buffer(3)]],
                    constant P         &p  [[buffer(4)]],
                    uint2 tgid [[threadgroup_position_in_grid]],
                    uint  lid  [[thread_index_in_threadgroup]])
{
    const uint K = p.K, N = p.N, M = p.M;
    threadgroup half Bt[64*32];
    auto tX = tensor<device half, dextents<int32_t,2>, tensor_inline>(X, dextents<int32_t,2>((int)K, (int)M));
    auto tC = tensor<device half, dextents<int32_t,2>, tensor_inline>(C, dextents<int32_t,2>((int)N, (int)M));
    auto tB = tensor<threadgroup half, extents<int32_t,32,64>, tensor_inline>(Bt, extents<int32_t,32,64>());
    constexpr auto d = matmul2d_descriptor(32, 32, 64, false, false, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const uint n0 = tgid.x*32, m0 = tgid.y*32;
    for (uint k0 = 0; k0 < K; k0 += 64) {
        for (uint i = lid; i < 64*32; i += 128) {     /* dequant tile int8->half */
            uint kk = i >> 5, nn = i & 31, gn = n0 + nn;
            Bt[i] = (half)((float)W[(ulong)gn*K + k0 + kk] * Ws[gn]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mX = tX.slice<64,32>((int)k0, (int)m0);
        auto mC = tC.slice<32,32>((int)n0, (int)m0);
        op.run(mX, tB, mC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)MSL";

int mg_init(void) {
    static int done = -1;
    if (done >= 0) return done;
    done = 0;
    g_dev = MTLCreateSystemDefaultDevice();
    if (!g_dev) { fprintf(stderr, "mtlgemm: no Metal device\n"); return 0; }
    snprintf(g_name, sizeof(g_name), "%s", g_dev.name.UTF8String);
    g_q = [g_dev newCommandQueue];
    MTLCompileOptions *opt = [MTLCompileOptions new];
    if (@available(macOS 26.0, *)) opt.languageVersion = MTLLanguageVersion4_0;
    else { fprintf(stderr, "mtlgemm: needs macOS 26+ (Metal 4)\n"); return 0; }
    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:kSrc options:opt error:&err];
    if (!lib) { fprintf(stderr, "mtlgemm: shader compile failed:\n%s\n",
                        err.localizedDescription.UTF8String); return 0; }
    g_psF16 = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_f16"] error:&err];
    g_psI8  = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_i8"]  error:&err];
    if (!g_psF16 || !g_psI8) { fprintf(stderr, "mtlgemm: pipeline failed\n"); return 0; }
    done = 1;
    return 1;
}
const char *mg_device_name(void) { return g_name; }

static int run(id<MTLComputePipelineState> ps, id<MTLBuffer> *bufs, size_t *offs,
               int nbuf, uint32_t K, uint32_t N, uint32_t M) {
    id<MTLCommandBuffer> cb = [g_q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    for (int i = 0; i < nbuf; i++) [ce setBuffer:bufs[i] offset:offs[i] atIndex:i];
    uint32_t p[3] = {K, N, M};
    [ce setBytes:p length:12 atIndex:nbuf];
    [ce dispatchThreadgroups:MTLSizeMake(N/32, M/32, 1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? 0 : -3;
}

int mg_gemm_f16(const void *A, const void *B, void *C, int M, int N, int K) {
    if (!mg_init()) return -1;
    if (M % 32 || N % 32 || K % 64) return -2;
    id<MTLBuffer> bufs[3]; size_t offs[3];
    if (!reg_find(A,&bufs[0],&offs[0]) || !reg_find(B,&bufs[1],&offs[1]) ||
        !reg_find(C,&bufs[2],&offs[2])) return -4;      /* not mg_alloc memory */
    memset(C, 0, (size_t)M*N*2);                         /* accumulate mode: C starts 0 */
    return run(g_psF16, bufs, offs, 3, K, N, M);
}

int mg_gemm_i8(const int8_t *W, const float *Ws, const void *X, void *C,
               int M, int N, int K) {
    if (!mg_init()) return -1;
    if (M % 32 || N % 32 || K % 64) return -2;
    id<MTLBuffer> bufs[4]; size_t offs[4];
    if (!reg_find(W,&bufs[0],&offs[0]) || !reg_find(Ws,&bufs[1],&offs[1]) ||
        !reg_find(X,&bufs[2],&offs[2]) || !reg_find(C,&bufs[3],&offs[3])) return -4;
    memset(C, 0, (size_t)M*N*2);
    return run(g_psI8, bufs, offs, 4, K, N, M);
}
