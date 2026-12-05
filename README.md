# naive-to-fast

Learning GPU kernels in public. Triton first, then CUDA.

Each kernel gets its own folder with:

- `reference.py`: the naive version (plain PyTorch or NumPy), used as the correctness oracle
- `triton_kernel.py` (and later `cuda/`): the optimized version
- `NOTES.md`: what I tried, what got faster, what didn't, and why

## Benchmarks

Measured with `python -m bench.run`. The GPU, CUDA runtime, torch and Triton versions are recorded with every run.

| # | Kernel | Shape | Naive | Optimized | Speedup | Notes |
|---|---|---|---:|---:|---:|---|
| 01 | vector add | 2^24 fp32 | - | - | - | memory-bound baseline |
| 02 | softmax (row-wise) | 4096x4096 fp32 | - | - | - | fused, one pass |

Empty cells mean not measured yet. I only fill them in from real runs.

## Layout

```
kernels/NN_name/   reference.py, triton_kernel.py, bench_spec.py, NOTES.md, results/
bench/run.py       correctness check + timing, writes kernels/NN_name/results/<gpu>.md
tests/             CPU-safe correctness tests (run in CI)
notes/             longer writeups and the reading list
```

Each kernel folder has a `bench_spec.py` (inputs, bytes moved, torch eager version) so the runner stays generic. To add a kernel, copy a folder and edit the spec.

## Setup (Linux, NVIDIA GPU)

Tested target: RTX 4060 8 GB (compute capability 8.9), NVIDIA driver 620, Python 3.12. The torch wheel bundles its own CUDA runtime, so the CUDA toolkit installed on the machine does not need to match it. The driver only has to be new enough. CUDA 13.2 shipped with the 595 driver branch, so 620 is well past it.

```bash
git clone https://github.com/Null-Phnix/naive-to-fast
cd naive-to-fast

uv venv --python 3.12 .venv
source .venv/bin/activate

# torch with CUDA 13.2 wheels. Triton 3.9 comes with it as a dependency.
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install -e ".[dev]"

python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `2.15.0+cu132 3.9.0 True NVIDIA GeForce RTX 4060 ...`. If it prints `False`, check `nvidia-smi` first.

On a machine with no GPU, skip the torch line. Everything under `tests/` still runs.

## Running

```bash
pytest -q                        # CPU-safe checks, no GPU needed
python -m bench.run 01_vector_add
python -m bench.run 02_softmax   # NumPy and torch only until a Triton kernel exists
```

For each size the runner first checks that torch eager and the Triton kernel match the NumPy reference, and stops reporting numbers for any that do not. Then it times NumPy on the CPU, torch eager on the GPU, and the Triton kernel on the GPU, and prints a markdown table of median milliseconds and effective GB/s. GPU timing uses `triton.testing.do_bench`, which warms up, synchronizes CUDA, and flushes the L2 cache between runs.

Results are written to `kernels/<name>/results/<gpu>.md` (for example `rtx4060.md`) plus a `.json` with the full environment. Commit the `.md` if you want it in the benchmark table.

With no CUDA device the runner prints `SKIP: no CUDA` and exits 0 without writing anything. `--sizes 1048576 4194304` runs a subset (`1024x1024` style for softmax).

CI runs only the CPU-safe checks. GPU numbers come from a local RTX 4060 or rented GPUs.
