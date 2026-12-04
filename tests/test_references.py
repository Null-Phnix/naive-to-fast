import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name, module):
    spec = importlib.util.spec_from_file_location(module, ROOT / "kernels" / name / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vector_add_reference():
    x, y = np.arange(8.0), np.ones(8)
    assert np.allclose(load("01_vector_add", "reference").vector_add(x, y), x + 1)


def test_softmax_rows_sum_to_one_and_are_stable():
    x = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
    out = load("02_softmax", "reference").softmax(x)
    assert np.allclose(out.sum(axis=-1), 1.0)
    assert np.isfinite(out).all()


def test_every_kernel_folder_has_reference_and_notes():
    for d in (ROOT / "kernels").iterdir():
        assert (d / "reference.py").exists() and (d / "NOTES.md").exists(), d.name
