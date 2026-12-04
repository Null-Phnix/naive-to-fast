"""Benchmark harness stub.

Usage: python bench/harness.py 01_vector_add
Loads kernels/<name>/reference.py and triton_kernel.py, checks they agree,
times both, and writes results/<name>.json with GPU and version info.
"""
import importlib.util
import json
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name: str, module: str):
    path = ROOT / "kernels" / name / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"{name}.{module}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def time_fn(fn, *args, warmup: int = 5, iters: int = 50, sync=None) -> float:
    """Median wall time in ms. Pass sync=torch.cuda.synchronize for GPU work."""
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(iters):
        if sync:
            sync()
        t = time.perf_counter()
        fn(*args)
        if sync:
            sync()
        times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    return times[len(times) // 2]


def env_info() -> dict:
    info = {"python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def main(name: str) -> None:
    # TODO per kernel: build inputs, run reference vs optimized, assert allclose, time both.
    raise SystemExit(f"benchmark for {name} not wired up yet; env={json.dumps(env_info())}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "01_vector_add")
