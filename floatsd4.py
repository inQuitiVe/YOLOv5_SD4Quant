"""FloatSD4 weights and small floating-point formats in plain PyTorch.

FloatSD4 stores a weight in 4 bits: a sign and a 3-bit exponent. The only values are 0 and
+-2^(e - offset) for e = 0..6, so a multiplication by a weight becomes an exponent addition.
The offset is shared by a layer or by a channel.

These functions give the same bits as the CUDA kernels in autoSD/quant/quant_cuda, which
tests/test_floatsd4.py checks. They run on any device, so the quantizer no longer needs CUDA.
"""

import math
from functools import lru_cache

import torch

SIGN = -(1 << 31)  # sign bit of an int32


def _split(x, mantissa):
    """Round to the nearest value with `mantissa` mantissa bits; return sign, exponent, mantissa."""
    shift = 23 - mantissa
    bits = x.contiguous().view(torch.int32)
    bits = (bits + (1 << (shift - 1))) & ~((1 << shift) - 1)
    return bits & SIGN, (bits >> 23) & 0xFF, bits & 0x7FFFFF


def sd4(x, offset):
    """Quantize to FloatSD4. `offset` is an int, or one int per entry of dimension 0."""
    x = x.float()
    if not isinstance(offset, int):
        offset = torch.as_tensor(offset, dtype=torch.int32, device=x.device).view(-1, *[1] * (x.ndim - 1))
    sign, exp, _ = _split(x, 0)
    low = 127 - offset
    high = low + 6
    exp_clipped = torch.minimum(exp, torch.as_tensor(high, dtype=exp.dtype, device=exp.device))
    out = (sign | (exp_clipped << 23)).view(torch.float32)
    return torch.where((exp < low) | (x == 0), torch.zeros_like(out), out)


def _fp(x, offset, exponent, mantissa, clip):
    sign, exp, mant = _split(x, mantissa)
    low = 127 - offset
    high = low if exponent == 0 else low + 2 ** exponent - (1 if mantissa else 2)
    smallest = (low << 23) | ((1 << (23 - mantissa)) if mantissa else 0)
    if clip:
        largest = (high << 23) | (0x7FFFFF & ~((1 << (23 - mantissa)) - 1))
    else:
        largest = 255 << 23

    magnitude = (exp << 23) | mant
    magnitude = torch.where((exp == low - 1) | ((exp == low) & (mant == 0)), smallest, magnitude)
    magnitude = torch.where(exp > high, largest, magnitude)
    out = (sign | magnitude.to(torch.int32)).view(torch.float32)
    return torch.where((exp < low - 1) | (x == 0), torch.zeros_like(out), out)


@lru_cache(maxsize=None)
def _fp_table(offset, exponent, mantissa, clip, device):
    """Result of _fp for every sign, exponent and mantissa that rounding can give."""
    bits = torch.arange(-(1 << (8 + mantissa)), 1 << (8 + mantissa)) << (23 - mantissa)
    return _fp(bits.to(torch.int32).view(torch.float32), offset, exponent, mantissa, clip).to(device)


def fp(x, offset, exponent, mantissa, clip=True):
    """Quantize to a float with the given exponent and mantissa bits.

    Values above the range become the largest value, or infinity when clip is False.
    """
    shift = 23 - mantissa
    bits = x.float().contiguous().view(torch.int32)
    index = ((bits + (1 << (shift - 1))) >> shift) + (1 << (8 + mantissa))
    table = _fp_table(offset, exponent, mantissa, clip, x.device)
    return table.index_select(0, index.view(-1)).view(x.shape)


def best_offset(x):
    """Offset that places the largest weight at the top of the FloatSD4 range."""
    largest = x.abs().max().item()
    bound = math.ceil(math.log2(largest))
    if 2 ** bound - largest > 2 ** (bound - 6):
        bound -= 1
    return 6 - bound


def is_sd4(x):
    """True if every channel of x holds only FloatSD4 values."""
    for channel in x.detach().float().flatten(1):
        magnitude = channel[channel != 0].abs()
        if len(magnitude) == 0:
            continue
        exponent = torch.log2(magnitude)
        if torch.any(exponent != exponent.round()) or exponent.max() - exponent.min() > 6:
            return False
    return True


class CudaKernels:
    """The functions of the CUDA extension that autoSD calls, on any device."""

    float_quantize_floatsd4_ex_dynamic = staticmethod(sd4)
    float_quantize_floatsd4_ex_cwise_dynamic = staticmethod(sd4)
    float_quantize_fp_dynamic = staticmethod(lambda x, offset, e, m: fp(x, offset, e, m, clip=False))
    float_quantize_fp_clip_dynamic = staticmethod(fp)
    float_quantize_fp8_152_nearest_dynamic = staticmethod(lambda x, offset: fp(x, offset, 5, 2, clip=False))
    float_quantize_fp8_152_clip_nearest_dynamic = staticmethod(lambda x, offset: fp(x, offset, 5, 2))
    float_quantize_fp8_143_nearest_dynamic = staticmethod(lambda x, offset: fp(x, offset, 4, 3, clip=False))
    float_quantize_fp8_143_clip_nearest_dynamic = staticmethod(lambda x, offset: fp(x, offset, 4, 3))
    float_quantize_fp8_134_nearest_dynamic = staticmethod(lambda x, offset: fp(x, offset, 3, 4, clip=False))
    float_quantize_fp8_134_clip_nearest_dynamic = staticmethod(lambda x, offset: fp(x, offset, 3, 4))

    @staticmethod
    def float_quantize_fp_clip_cwise_dynamic(x, offset, e, m):
        return torch.stack([fp(channel, *args) for channel, *args in zip(x, offset, e, m)])
