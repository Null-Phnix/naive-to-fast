"""CPU-only tests for the benchmark runner. No torch, triton or GPU needed."""
import numpy as np
import pytest

from bench import run


def test_gbps_vector_add_example():
    # 3 arrays of 2^24 fp32 in 1 ms is 3 * 64 MiB = 201.3 GB/s
    assert run.gbps(3 * 2**24 * 4, 1.0) == pytest.approx(201.326592)


def test_gpu_slug():
    assert run.gpu_slug("NVIDIA GeForce RTX 4060") == "rtx4060"
    assert run.gpu_slug("NVIDIA GeForce RTX 4060 Laptop GPU") == "rtx4060"
    assert run.gpu_slug("NVIDIA A100-SXM4-80GB") == "nvidiaa100sxm480gb"


def test_check_close_accepts_match_and_rejects_mismatch():
    want = np.arange(4, dtype=np.float32)
    run.check_close("ok", want.copy(), want, 0.0, 0.0)
    with pytest.raises(run.CorrectnessError, match="max abs error"):
        run.check_close("bad", want + 1, want, 1e-5, 1e-6)
    with pytest.raises(run.CorrectnessError, match="shape"):
        run.check_close("shape", want[:2], want, 0.0, 0.0)


def rows():
    return [
        {
            "label": "2^20",
            "bytes": 3 * 2**20 * 4,
            "results": {"cpu": {"ms": 2.0}, "torch": {"ms": 0.1}, "triton": {"ms": 0.05}},
        },
        {
            "label": "2^22",
            "bytes": 3 * 2**22 * 4,
            "results": {"cpu": {"ms": 9.0}, "torch": {"ms": 0.4}, "triton": {"error": "boom"}},
        },
    ]


def test_render_table_shape_and_speedup():
    lines = run.render_table(rows()).splitlines()
    assert len(lines) == 4  # header, divider, two rows
    assert lines[0].startswith("| size | NumPy CPU ms |")
    assert lines[0].endswith("| Triton vs torch |")
    assert lines[2].endswith("| 2.00x |")  # 0.1 / 0.05
    assert "WRONG" in lines[3]
    assert lines[3].endswith("| - |")


def test_render_table_without_triton_has_no_speedup_column():
    r = rows()[:1]
    r[0]["results"]["triton"] = None
    table = run.render_table(r)
    assert "Triton vs torch" not in table
    assert "| - | - |" in table


def test_missing_kernel_lists_available_ones():
    with pytest.raises(SystemExit, match="01_vector_add"):
        run.load_kernel("99_nope")


@pytest.mark.parametrize("name", ["01_vector_add", "02_softmax"])
def test_specs_load_and_are_self_consistent(name):
    _, spec, ref, triton_fn = run.load_kernel(name)
    size = spec.SIZES[0]
    inputs = spec.make_inputs(size)
    out = ref(*inputs)
    assert out.dtype == np.float32
    assert spec.bytes_moved(size) > 0
    assert spec.label(size)
    if name == "02_softmax":
        assert triton_fn is None  # left for Josii to write


def test_triton_kernel_file_imports_without_triton():
    _, _, _, triton_fn = run.load_kernel("01_vector_add")
    assert triton_fn is not None
    try:
        import triton  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="README"):
            triton_fn(None, None)


def test_main_skips_cleanly_without_cuda(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(run, "cuda_status", lambda: (False, "torch cannot see a CUDA device"))
    out = tmp_path / "r.md"
    assert run.main(["01_vector_add", "--out", str(out)]) == 0
    assert "SKIP: no CUDA" in capsys.readouterr().out
    assert not out.exists()


def test_cuda_status_never_raises():
    ok, reason = run.cuda_status()
    assert isinstance(ok, bool) and isinstance(reason, str)


def test_parse_size():
    _, vec, _, _ = run.load_kernel("01_vector_add")
    _, soft, _, _ = run.load_kernel("02_softmax")
    assert vec.parse_size("1048576") == 1048576
    assert soft.parse_size("512x1024") == (512, 1024)


@pytest.mark.parametrize("returned", [0.5, [0.5]])
def test_time_gpu_accepts_both_do_bench_return_shapes(monkeypatch, returned):
    import sys
    import types

    fake = types.ModuleType("triton.testing")
    fake.do_bench = lambda fn, **kw: returned
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    monkeypatch.setitem(sys.modules, "triton.testing", fake)
    sys.modules["triton"].testing = fake
    assert run.time_gpu(lambda: None) == 0.5
