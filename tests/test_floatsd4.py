"""Compare floatsd4.py bit by bit with the original CUDA rounding functions, compiled for the CPU."""

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TESTS = Path(__file__).parent
sys.path.insert(0, str(TESTS.parent))
from floatsd4 import CudaKernels, best_offset, fp, is_sd4, sd4  # noqa: E402

FP8 = ['152_nearest', '152_clip_nearest', '143_nearest', '143_clip_nearest', '134_nearest', '134_clip_nearest']


@pytest.fixture(scope='module')
def kernel(tmp_path_factory):
    lib = tmp_path_factory.mktemp('kernel') / 'kernel.so'
    subprocess.check_call(['c++', '-O1', '-w', '-shared', '-fPIC', '-std=c++14',
                           str(TESTS / 'kernel_reference.cpp'), '-o', str(lib)])
    run = ctypes.CDLL(str(lib)).run
    pointer = ctypes.POINTER(ctypes.c_uint32)

    def call(x, kind, offset, exponent=0, mantissa=0):
        bits, out = x.numpy().view(np.uint32), np.zeros(len(x), np.uint32)
        run(kind, bits.ctypes.data_as(pointer), out.ctypes.data_as(pointer), len(x), offset, exponent, mantissa)
        return torch.from_numpy(out.view(np.float32))
    return call


@pytest.fixture(scope='module')
def values():
    """Random values of four magnitudes, and every exponent from 2^-27 to 2^22 next to each rounding point."""
    rng = np.random.default_rng(0)
    random = np.concatenate([rng.normal(0, scale, 50000) for scale in (1e-4, 1e-2, 1, 50)]).astype(np.float32)
    exponent = np.arange(100, 150, dtype=np.uint32)[:, None] << 23
    points = np.array([0] + [(1 << b) + d for b in range(17, 23) for d in (-1, 0, 1)] + [(1 << 23) - 1], np.uint32)
    edges = (exponent | points).ravel()
    edges = np.concatenate([edges, edges | 0x80000000]).view(np.float32)
    return torch.from_numpy(np.concatenate([random, edges, np.float32([0, 1e-30, 1e30])]))


@pytest.mark.parametrize('offset', range(-3, 25, 3))
def test_same_as_cuda_kernels(kernel, values, offset):
    assert torch.equal(sd4(values, offset), kernel(values, 0, offset))
    for i, name in enumerate(FP8):
        assert torch.equal(getattr(CudaKernels, f'float_quantize_fp8_{name}_dynamic')(values, offset),
                           kernel(values, 3 + i, offset))
    for exponent, mantissa in ((5, 2), (4, 3), (3, 4), (2, 5), (3, 0)):
        assert torch.equal(fp(values, offset, exponent, mantissa, clip=False),
                           kernel(values, 1, offset, exponent, mantissa))
        assert torch.equal(fp(values, offset, exponent, mantissa),
                           kernel(values, 2, offset, exponent, mantissa))


def test_fifteen_values(values):
    levels = torch.unique(sd4(values, 8)).tolist()
    assert levels == sorted([0] + [s * 2.0 ** (e - 8) for s in (1, -1) for e in range(7)])


def test_one_offset_per_channel():
    x = torch.randn(4, 3, 3, 3)
    offsets = [5, 6, 7, 8]
    assert torch.equal(sd4(x, offsets), torch.stack([sd4(c, o) for c, o in zip(x, offsets)]))


def test_best_offset_keeps_quantized_weights():
    x = torch.randn(1000) * 0.3
    q = sd4(x, best_offset(x))
    assert is_sd4(q[None]) and not is_sd4(x[None])
    assert torch.equal(sd4(q, best_offset(q)), q)
