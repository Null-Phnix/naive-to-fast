"""Benchmark runner.

    python -m bench.run 01_vector_add
    python -m bench.run 01_vector_add --sizes 1048576 16777216

For each size it checks correctness first (every implementation against the
NumPy reference), then times:

    cpu     NumPy reference on the CPU
    torch   PyTorch eager on the GPU
    triton  the Triton kernel in kernels/<name>/triton_kernel.py, if it exists

GPU timing uses triton.testing.do_bench: warmup, CUDA synchronization, an L2
cache flush between runs, and the median of many runs. If CUDA is not
available the runner says so and exits 0 without writing anything.

Each kernel folder has a bench_spec.py that says what the inputs are, how many
bytes the kernel must move, and what the torch eager version is.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import platform
import re
import statistics
import sys
import time
from collections.abc import Callable
from datetime import date
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Columns, in table order: (key, heading)
IMPLS = (("cpu", "NumPy CPU"), ("torch", "torch eager"), ("triton", "Triton"))


class CorrectnessError(Exception):
    pass


# ---------------------------------------------------------------- pure helpers


def gbps(nbytes: int, ms: float) -> float:
    """Effective bandwidth in GB/s (1 GB = 1e9 bytes) for a run of `ms` milliseconds."""
    return nbytes / (ms * 1e-3) / 1e9


def gpu_slug(name: str) -> str:
    """'NVIDIA GeForce RTX 4060 Laptop GPU' -> 'rtx4060'. Falls back to a plain slug."""
    m = re.search(r"\b(rtx|gtx)\s*(\d{3,4})\b", name, re.IGNORECASE)
    if m:
        return f"{m.group(1).lower()}{m.group(2)}"
    return re.sub(r"[^a-z0-9]+", "", name.lower()) or "gpu"


def check_close(label: str, got, want, rtol: float, atol: float) -> None:
    """Raise CorrectnessError unless `got` matches `want` within tolerance."""
    import numpy as np

    got = np.asarray(got)
    if got.shape != want.shape:
        raise CorrectnessError(f"{label}: shape {got.shape}, expected {want.shape}")
    if not np.allclose(got, want, rtol=rtol, atol=atol):
        err = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
        raise CorrectnessError(f"{label}: max abs error {err:.3g} (rtol={rtol}, atol={atol})")


def fmt_cell(result: dict | None, nbytes: int) -> tuple[str, str]:
    """(ms, GB/s) strings for one implementation at one size."""
    if result is None:
        return "-", "-"
    if "error" in result:
        return "WRONG", "-"
    ms = result["ms"]
    return f"{ms:.4f}" if ms < 10 else f"{ms:.2f}", f"{gbps(nbytes, ms):.1f}"


def render_table(rows: list[dict], impls=IMPLS) -> str:
    """Markdown table. Each row: {'label', 'bytes', 'results': {impl: {'ms'}|{'error'}|None}}."""
    head = ["size"]
    for _, title in impls:
        head += [f"{title} ms", f"{title} GB/s"]
    show_speedup = any(r["results"].get("triton") and r["results"].get("torch") for r in rows)
    if show_speedup:
        head.append("Triton vs torch")
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for r in rows:
        cells = [r["label"]]
        for key, _ in impls:
            cells += fmt_cell(r["results"].get(key), r["bytes"])
        if show_speedup:
            t, g = r["results"].get("triton"), r["results"].get("torch")
            ok = t and g and "ms" in t and "ms" in g
            cells.append(f"{g['ms'] / t['ms']:.2f}x" if ok else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ loading


def load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_kernel(name: str):
    """Return (folder, spec module, reference fn, triton fn or None)."""
    folder = ROOT / "kernels" / name
    if not (folder / "bench_spec.py").exists():
        known = sorted(p.name for p in (ROOT / "kernels").iterdir() if (p / "bench_spec.py").exists())
        raise SystemExit(f"no benchmark for '{name}'. Available: {', '.join(known) or 'none'}")
    spec = load_module(folder / "bench_spec.py", f"{name}_spec")
    ref = getattr(load_module(folder / "reference.py", f"{name}_ref"), spec.FN)
    triton_fn = None
    if (folder / "triton_kernel.py").exists():
        triton_fn = getattr(load_module(folder / "triton_kernel.py", f"{name}_triton"), spec.FN, None)
    return folder, spec, ref, triton_fn


# ------------------------------------------------------------------- timing


def cuda_status() -> tuple[bool, str]:
    """(usable, reason). Never raises."""
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"
    if not torch.cuda.is_available():
        return False, "torch cannot see a CUDA device"
    return True, torch.cuda.get_device_name(0)


def time_cpu(fn: Callable[[], Any]) -> float:
    """Median wall-clock ms. Repeats are chosen so a size takes about a second."""
    fn()
    t0 = time.perf_counter()
    fn()
    first = time.perf_counter() - t0
    reps = max(5, min(50, int(1.0 / max(first, 1e-6))))
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def time_gpu(fn: Callable[[], Any]) -> float:
    """Median ms of a CUDA callable: warmup, synchronized, L2 flushed between runs."""
    import triton.testing

    res = triton.testing.do_bench(fn, warmup=50, rep=200, quantiles=[0.5])
    return float(res[0] if isinstance(res, (list, tuple)) else res)


# ---------------------------------------------------------------------- run


def bench_size(spec, ref, triton_fn, size, device: str) -> dict:
    """Check correctness, then time every available implementation at one size."""
    import torch

    inputs = spec.make_inputs(size)
    want = ref(*inputs)
    tensors = [torch.from_numpy(a).to(device) for a in inputs]
    time_dev = time_gpu if device == "cuda" else time_cpu

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    impls: dict[str, Callable[[], Any] | None] = {
        "cpu": lambda: ref(*inputs),
        "torch": lambda: spec.torch_eager(*tensors),
        "triton": (lambda: triton_fn(*tensors)) if (triton_fn and device == "cuda") else None,
    }
    results: dict[str, dict | None] = {}
    for key, fn in impls.items():
        if fn is None:
            results[key] = None
            continue
        if key != "cpu":
            out = fn()
            sync()
            try:
                check_close(f"{key} @ {spec.label(size)}", out.cpu().numpy(), want, spec.RTOL, spec.ATOL)
            except CorrectnessError as e:
                results[key] = {"error": str(e)}
                continue
        results[key] = {"ms": time_dev(fn) if key != "cpu" else time_cpu(fn)}
    return results


def environment(device: str) -> dict:
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    import numpy
    import torch

    info["numpy"] = numpy.__version__
    info["torch"] = torch.__version__
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        info["cuda_runtime"] = torch.version.cuda
        try:
            import triton

            info["triton"] = triton.__version__
        except ImportError:
            pass
    return info


def render_report(name: str, spec, env: dict, rows: list[dict]) -> str:
    gpu = env.get("gpu", "CPU only")
    lines = [
        f"# {name}: {gpu}",
        "",
        f"{spec.TITLE}. Measured {date.today().isoformat()}.",
        "",
        "| item | value |",
        "|---|---|",
    ]
    for k in ("gpu", "compute_capability", "cuda_runtime", "torch", "triton", "numpy", "python"):
        if k in env:
            lines.append(f"| {k.replace('_', ' ')} | {env[k]} |")
    lines += [
        "",
        render_table(rows),
        "",
        "Median of many runs. GPU times come from `triton.testing.do_bench` (warmup, CUDA sync, L2 flush).",
        f"GB/s counts the bytes the kernel must move ({spec.BYTES_NOTE}). `-` means not available, `WRONG` means it failed the correctness check.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("kernel", help="folder name under kernels/, e.g. 01_vector_add")
    ap.add_argument("--sizes", nargs="+", help="override the sizes: 1048576 for vector add, 1024x1024 for softmax")
    ap.add_argument("--out", type=pathlib.Path, help="markdown output path (default: kernels/<name>/results/<gpu>.md)")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                    help="cpu only exercises the harness on a machine with torch but no GPU; no Triton, nothing is written")
    args = ap.parse_args(argv)

    folder, spec, ref, triton_fn = load_kernel(args.kernel)

    device = args.device
    if device == "cuda":
        ok, why = cuda_status()
        if not ok:
            print(f"SKIP: no CUDA ({why}). Nothing was run and nothing was written.")
            return 0
        print(f"GPU: {why}")
    else:
        try:
            import torch  # noqa: F401
        except ImportError:
            print("SKIP: torch is not installed.")
            return 0

    sizes = [spec.parse_size(s) for s in args.sizes] if args.sizes else list(spec.SIZES)
    if triton_fn is None:
        print(f"note: no `{spec.FN}` in kernels/{args.kernel}/triton_kernel.py, so the Triton column is empty")

    rows, failed = [], False
    for size in sizes:
        print(f"  {spec.label(size)} ...", flush=True)
        results = bench_size(spec, ref, triton_fn, size, device)
        for r in results.values():
            if r and "error" in r:
                failed = True
                print(f"    FAILED correctness: {r['error']}")
        rows.append({"label": spec.label(size), "bytes": spec.bytes_moved(size), "results": results})

    env = environment(device)
    report = render_report(args.kernel, spec, env, rows)
    print("\n" + report)

    if device == "cuda":
        out = args.out or folder / "results" / f"{gpu_slug(env['gpu'])}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report)
        out.with_suffix(".json").write_text(json.dumps({"env": env, "rows": rows}, indent=2) + "\n")
        print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
