import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from soluzione import packed_attention as attention


def sample(b=2, h=6, g=2, n=11, d=3, e=5, dtype=torch.float64, strided=False):
    rng = torch.Generator().manual_seed(7171)

    def tensor(heads, width):
        x = torch.randn(b, heads, n, width * (2 if strided else 1), generator=rng, dtype=dtype)
        return (x[..., ::2] if strided else x).requires_grad_()

    ids = torch.randint(-1, 3, (b, n), generator=rng)
    return tensor(h, d), tensor(g, d), tensor(g, e), ids


def dense(q, k, v, ids, window):
    n = ids.shape[1]
    good = ids[:, None, :, None] >= 0
    q, k, v = (torch.where(good, x, 0.) for x in (q, k, v))
    key = torch.arange(q.shape[1]) // (q.shape[1] // k.shape[1])
    i = torch.arange(n)
    distance = i[:, None] - i
    keep = (ids[:, :, None] == ids[:, None, :])[:, None] & good
    keep = keep & (distance >= 0) & (distance < window)
    scores = (q @ k[:, key].transpose(-1, -2)) / math.sqrt(q.shape[-1])
    scores = torch.where(good, scores.masked_fill(~keep, -torch.inf), 0.)
    return torch.where(good, scores.softmax(-1) @ v[:, key], 0.)


def compare(args, window, chunk):
    q, k, v, ids = args
    copies = [x.detach().clone() for x in args]
    out = attention(q, k, v, ids, window, chunk)
    expected = dense(q, k, v, ids, window)
    tol = 3e-5 if q.dtype == torch.float32 else 2e-10
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)
    dy = torch.cos(torch.arange(out.numel(), dtype=out.dtype)).reshape_as(out)
    grad = lambda x: torch.autograd.grad(x, (q, k, v), dy)
    for a, b in zip(grad(out), grad(expected)):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
        assert not a.masked_select(ids[:, None, :, None] < 0).count_nonzero()
    for before, after in zip(copies, args):
        torch.testing.assert_close(before, after, equal_nan=True, atol=0, rtol=0)


def test_grouped_heads():
    compare(sample(h=12, g=3, d=4, e=2), 9, 3)


def test_repeated_segment_ids():
    args = sample(b=1, n=9)
    args[-1][0] = torch.tensor([2, 1, 2, 1, 2, -1, 1, 2, 2])
    for window in (1, 3, 5, 50):
        compare(args, window, 4)


def test_noncontiguous():
    compare(sample(n=17, h=4, g=4, strided=True, dtype=torch.float32), 4, 6)


def test_masked_nonfinite():
    args = sample(n=21)
    args[-1][:, 3::5] = -1
    with torch.no_grad():
        for x, z in zip(args[:3], [torch.nan, torch.inf, -torch.inf]):
            x.masked_fill_(args[-1][:, None, :, None] < 0, z)
    compare(args, 7, 5)


def test_no_valid_query():
    args = sample(n=7)
    args[-1].fill_(-1)
    compare(args, 2, 1)


def test_empty_sequence():
    compare(sample(n=0), 1, 8)


def test_logits_and_ties():
    q, k, v, ids = sample(b=1, n=9, h=4, g=1)
    ids.zero_()
    with torch.no_grad():
        q.mul_(100.)
        k.mul_(100.)
        k[:, :, 1::2] = k[:, :, :-1:2]
    compare((q, k, v, ids), 6, 2)


def test_mqa_and_short_tail():
    compare(sample(b=3, h=8, g=1, n=37, d=5, e=7), 11, 6)
    compare(sample(b=1, h=1, g=1, n=1, d=2, e=1), 1, 2)


def test_validation():
    q, k, v, ids = sample()
    for args in [(q, k, v, ids, 0, 3), (q, k, v, ids, 3, -1),
                 (q[:, :-1], k, v, ids, 3, 2), (q, k, v[:, :, :-1], ids, 3, 2),
                 (q, k, v, ids[:, :-1], 3, 2), (q, k[..., :2], v, ids, 3, 2)]:
        try:
            attention(*args)
        except ValueError:
            continue
        raise AssertionError('Expected ValueError')


def test_bounded_blocks():
    class Guard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (list, tuple)) else (out,)):
                if isinstance(t, torch.Tensor):
                    assert sum(size >= 521 for size in t.shape) < 2, t.shape
                    assert t.numel() < 521 * 521, t.shape
            return out

    args = sample(b=1, n=521, h=4, g=2, d=3, e=2)
    expected = dense(*args, 17)
    with Guard():
        out = attention(*args, 17, 13)
    torch.testing.assert_close(out, expected, atol=2e-10, rtol=2e-10)
