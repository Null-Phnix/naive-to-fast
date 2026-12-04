"""Triton vector add. Imports lazily so CPU-only machines can still load the folder."""


def vector_add(x, y, block_size: int = 1024):
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

    out = torch.empty_like(x)
    n = x.numel()
    _add[(triton.cdiv(n, block_size),)](x, y, out, n, BLOCK=block_size)
    return out
