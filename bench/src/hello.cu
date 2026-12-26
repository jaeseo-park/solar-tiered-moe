#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(int *o){ o[threadIdx.x] = threadIdx.x * 2; }
int main(){ int *d; cudaMalloc(&d, 64*4); k<<<1,64>>>(d); int h[64]; cudaMemcpy(h, d, 256, cudaMemcpyDeviceToHost);
 cudaDeviceProp pr; cudaGetDeviceProperties(&pr, 0); int drv=0, rt=0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
 printf("h[63]=%d dev=%s sm_%d%d SMs=%d L2=%d MB memclk=%d kHz busw=%d drv=%d rt=%d\n", h[63], pr.name, pr.major, pr.minor, pr.multiProcessorCount, pr.l2CacheSize>>20, 0, 0, drv, rt); return 0; }
