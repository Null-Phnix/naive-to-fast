# naive-to-fast

Learning GPU kernels in public. Triton first, then CUDA.

Each kernel gets its own folder with:

- `reference.py`: the naive version (plain PyTorch or NumPy), used as the correctness oracle
- `triton_kernel.py` (and later `cuda/`): the optimized version
- `NOTES.md`: what I tried, what got faster, what didn't, and why

## Benchmarks

Measured with `bench/harness.py`. GPU, driver, and versions are recorded with every run.

| # | Kernel | Shape | Naive | Optimized | Speedup | Notes |
|---|---|---|---:|---:|---:|---|
| 01 | vector add | 2^24 fp32 | - | - | - | memory-bound baseline |
| 02 | softmax (row-wise) | 4096x4096 fp32 | - | - | - | fused, one pass |

Empty cells mean not measured yet. I only fill them in from real runs.

## Layout

```
kernels/NN_name/   reference.py, triton_kernel.py, NOTES.md
bench/harness.py   timing + correctness checks, writes results/*.json
tests/             CPU-safe correctness tests (run in CI)
notes/             longer writeups and the reading list
```

## Running

```bash
pip install -e ".[dev]"        # CPU: tests only
pip install -e ".[gpu]"        # needs CUDA + Triton
pytest                          # CPU-safe checks
python bench/harness.py 01_vector_add
```

CI runs only the CPU-safe checks. GPU numbers come from my own machine (RTX 4060 8GB) or rented GPUs.
