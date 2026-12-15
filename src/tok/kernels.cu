extern "C" __device__ __forceinline__ unsigned short f32_to_bf16_rne(float f) {
    unsigned int x = __float_as_uint(f);
    if ((x & 0x7fffffffu) > 0x7f800000u)
        return (unsigned short)((x >> 16) | 0x0040u);
    unsigned int lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;
    return (unsigned short)(x >> 16);
}

extern "C" __global__ void dequant_int4_bf16(
    const unsigned char* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    unsigned short* __restrict__ out,
    unsigned int numel,
    unsigned int group_size)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    unsigned int q = (qweight[i >> 1] >> ((i & 1u) * 4u)) & 0xFu;
    unsigned int g = i / group_size;
    float w = ((float)q - zeros[g]) * scales[g];
    out[i] = f32_to_bf16_rne(w);
}
