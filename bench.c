/* bench.c — correctness + throughput for mtlgemm on real shapes.
 * Shapes are MoE-expert-sized (Qwen3.6 gate/up: N=1024? here generic) plus a
 * fat square. CPU f64 reference; rel-err vs ref RMS. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mtlgemm.h"

typedef uint16_t f16;
static float f16f(f16 h){ /* half -> float */
    uint32_t s=(h&0x8000)<<16, e=(h>>10)&0x1F, m=h&0x3FF, u;
    if(!e){ if(!m) u=s; else { e=113; while(!(m&0x400)){m<<=1;e--;} m&=0x3FF; u=s|(e<<23)|(m<<13);} }
    else if(e==31) u=s|0x7F800000|(m<<13);
    else u=s|((e+112)<<23)|(m<<13);
    float f; memcpy(&f,&u,4); return f;
}
static f16 ff16(float f){ /* float -> half (round-to-nearest) */
    uint32_t u; memcpy(&u,&f,4);
    uint32_t s=(u>>16)&0x8000; int e=((u>>23)&0xFF)-112; uint32_t m=u&0x7FFFFF;
    if(e<=0) return (f16)s;
    if(e>=31) return (f16)(s|0x7C00);
    uint32_t h=s|(e<<10)|(m>>13);
    if(m&0x1000) h++;
    return (f16)h;
}
static double now_s(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static unsigned rng=42; static float fr(void){ rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFFFFFF)/(float)0xFFFFFF-0.5f; }

static void bench_i8(int M,int N,int K,int reps){
    int8_t *W=(int8_t*)mg_alloc((size_t)N*K); float *Ws=(float*)mg_alloc(N*4);
    f16 *X=(f16*)mg_alloc((size_t)M*K*2), *C=(f16*)mg_alloc((size_t)M*N*2);
    for(size_t i=0;i<(size_t)N*K;i++) W[i]=(int8_t)(fr()*254.f);
    for(int i=0;i<N;i++) Ws[i]=(0.5f+fr()+0.5f)*2e-3f;
    for(size_t i=0;i<(size_t)M*K;i++) X[i]=ff16(fr()*2.f);
    double best=1e30;
    for(int r=0;r<reps;r++){ double t0=now_s();
        if(mg_gemm_i8(W,Ws,X,C,M,N,K)){ printf("gemm_i8 FAILED\n"); return; }
        double dt=now_s()-t0; if(dt<best)best=dt; }
    /* reference on a row subset */
    double rms=0, err=0; int rows=M<8?M:8;
    for(int m0=0;m0<rows;m0++) for(int n0=0;n0<N;n0+=37){
        double a=0; for(int k=0;k<K;k++) a+=f16f(X[(size_t)m0*K+k])*(double)W[(size_t)n0*K+k]*Ws[n0];
        double c=f16f(C[(size_t)m0*N+n0]);
        rms+=a*a; double d=c-a; err+=d*d;
    }
    double rel=sqrt(err/(rms+1e-30));
    printf("i8  M=%-5d N=%-5d K=%-5d  %8.2f ms  %7.0f GFLOP/s  rel-err %.2e %s\n",
           M,N,K,best*1e3,2.0*M*N*K/best/1e9,rel,rel<0.02?"PASS":"FAIL");
}
static void bench_f16(int M,int N,int K,int reps){
    f16 *A=(f16*)mg_alloc((size_t)M*K*2), *B=(f16*)mg_alloc((size_t)K*N*2), *C=(f16*)mg_alloc((size_t)M*N*2);
    for(size_t i=0;i<(size_t)M*K;i++) A[i]=ff16(fr());
    for(size_t i=0;i<(size_t)K*N;i++) B[i]=ff16(fr()*0.1f);
    double best=1e30;
    for(int r=0;r<reps;r++){ double t0=now_s();
        if(mg_gemm_f16(A,B,C,M,N,K)){ printf("gemm_f16 FAILED\n"); return; }
        double dt=now_s()-t0; if(dt<best)best=dt; }
    double rms=0, err=0; int rows=M<8?M:8;
    for(int m0=0;m0<rows;m0++) for(int n0=0;n0<N;n0+=37){
        double a=0; for(int k=0;k<K;k++) a+=f16f(A[(size_t)m0*K+k])*f16f(B[(size_t)k*N+n0]);
        double c=f16f(C[(size_t)m0*N+n0]);
        rms+=a*a; double d=c-a; err+=d*d;
    }
    double rel=sqrt(err/(rms+1e-30));
    printf("f16 M=%-5d N=%-5d K=%-5d  %8.2f ms  %7.0f GFLOP/s  rel-err %.2e %s\n",
           M,N,K,best*1e3,2.0*M*N*K/best/1e9,rel,rel<0.02?"PASS":"FAIL");
}

int main(void){
    if(!mg_init()){ printf("no neural-accelerator path\n"); return 1; }
    printf("mtlgemm on %s\n\n", mg_device_name());
    bench_i8 (32,  1024, 2048, 5);   /* MoE expert gate/up, batch 32 */
    bench_i8 (32,  2048, 1024, 5);   /* MoE expert down */
    bench_i8 (256, 4096, 4096, 5);   /* fat quantized GEMM */
    bench_f16(256, 4096, 4096, 5);   /* fat half GEMM */
    bench_f16(1024,4096, 4096, 3);
    return 0;
}
