"""Triton vector add.

Imports are guarded so a machine without torch/triton can still load this file
(the CPU tests do). Calling vector_add without them raises a clear error.
"""
try:
    import torch
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if HAVE_TRITON:

    @triton.jit
    def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)


def vector_add(x, y, block_size: int = 1024):
    if not HAVE_TRITON:
        raise RuntimeError("torch and triton are required: see the README setup section")
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, block_size),)
    _add_kernel[grid](x, y, out, n, BLOCK=block_size)
    return out
