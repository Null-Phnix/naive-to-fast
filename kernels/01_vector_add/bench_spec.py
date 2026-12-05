"""Benchmark spec for vector add (CPU-safe: numpy only at import time)."""
import numpy as np

FN = "vector_add"
TITLE = "Vector add, fp32"
SIZES = [2**20, 2**22, 2**24, 2**26]
RTOL, ATOL = 0.0, 0.0  # one fp32 add per element, so results should be bit-identical
BYTES_NOTE = "read x, read y, write out"


def label(n: int) -> str:
    return f"2^{n.bit_length() - 1}" if n & (n - 1) == 0 else str(n)


def parse_size(text: str) -> int:
    return int(text)


def make_inputs(n: int):
    rng = np.random.default_rng(0)
    return rng.standard_normal(n, dtype=np.float32), rng.standard_normal(n, dtype=np.float32)


def bytes_moved(n: int) -> int:
    return 3 * n * 4


def torch_eager(x, y):
    return x + y
