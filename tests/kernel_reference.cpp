// Compiles the original CUDA rounding functions as ordinary C++, to compare them with floatsd4.py.
#include <cstdint>
#define __device__
#define __forceinline__ inline
#include "../autoSD/quant/quant_cuda/bit_helper.cu"

extern "C" void run(int kind, const uint32_t *in, uint32_t *out, int n, int bias, int e, int m) {
  for (int i = 0; i < n; i++) {
    uint32_t x = in[i];
    switch (kind) {
      case 0: out[i] = round_floatsd4_ex_float_dynamic(x, bias); break;
      case 1: out[i] = round_fp_float_nearest_dynamic(x, bias, e, m); break;
      case 2: out[i] = round_fp_clip_float_nearest_dynamic(x, bias, e, m); break;
      case 3: out[i] = round_fp8_152_float_nearest_dynamic(x, bias); break;
      case 4: out[i] = round_fp8_152_clip_float_nearest_dynamic(x, bias); break;
      case 5: out[i] = round_fp8_143_float_nearest_dynamic(x, bias); break;
      case 6: out[i] = round_fp8_143_clip_float_nearest_dynamic(x, bias); break;
      case 7: out[i] = round_fp8_134_float_nearest_dynamic(x, bias); break;
      case 8: out[i] = round_fp8_134_clip_float_nearest_dynamic(x, bias); break;
    }
  }
}
