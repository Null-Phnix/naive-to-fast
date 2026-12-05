"""Benchmark spec for row-wise softmax (CPU-safe: numpy only at import time).

There is no triton_kernel.py in this folder on purpose. When you add one that
defines `softmax(x)` taking a 2D fp32 CUDA tensor, `python -m bench.run 02_softmax`
picks it up and fills in the Triton column.
"""
import numpy as np

FN = "softmax"
TITLE = "Row-wise softmax, fp32"
SIZES = [(1024, 1024), (2048, 2048), (4096, 4096), (4096, 8192)]
RTOL, ATOL = 1e-4, 1e-6
BYTES_NOTE = "read the matrix once, write it once"


def label(size) -> str:
    return f"{size[0]}x{size[1]}"


def parse_size(text: str):
    rows, cols = text.lower().split("x")
    return int(rows), int(cols)


def make_inputs(size):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(size, dtype=np.float32) * 4,)


def bytes_moved(size) -> int:
    return 2 * size[0] * size[1] * 4


def torch_eager(x):
    import torch

    return torch.softmax(x, dim=-1)
