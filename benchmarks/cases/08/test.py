import torch
from torch.utils._python_dispatch import TorchDispatchMode

from soluzione import fused_ce


def data(n=7, d=5, c=13, dtype=torch.float64, strided=False):
    rng = torch.Generator().manual_seed(941)

    def tensor(*shape):
        x = torch.randn(*shape[:-1], shape[-1] * (2 if strided else 1), generator=rng, dtype=dtype)
        return (x[..., ::2] if strided else x).requires_grad_()

    t = torch.randint(c, (n,), generator=rng)
    t[2::4] = -100
    a = torch.rand(n, dtype=dtype, generator=rng)
    a[1::5] = 0.
    return tensor(n, d), tensor(c, d), tensor(c), t, a


def reference(x, w, bias, target, weight, eps):
    z = x @ w.t() + bias
    p = z.log_softmax(1)
    loss = -(1 - eps) * p[torch.arange(x.shape[0]), target.clamp_min(0)] - eps * p.mean(1)
    a = weight * (target != -100)
    return (loss * a).sum() / (a.sum() if a.sum() else 1.)


def compare(args, eps, block, fn=fused_ce):
    snapshot = [a.detach().clone() for a in args]
    out = fn(*args, eps, block)
    expected = reference(*args, eps)
    tol = 5e-5 if args[0].dtype == torch.float32 else 2e-9
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)
    dy = out.new_tensor(-2.375)
    for a, b in zip(torch.autograd.grad(out, args[:3], dy),
                    torch.autograd.grad(expected, args[:3], dy)):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    for before, after in zip(snapshot, args):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_weighted_loss_and_backward():
    compare(data(), .125, 4)


def test_label_smoothing_limits():
    for eps in (0., 1.):
        compare(data(n=9, c=11), eps, 1)


def test_zero_weight_and_ignored():
    args = data()
    args[-1].zero_()
    compare(args, .4, 3)
    args[-1].fill_(2.)
    args[-2].fill_(-100)
    compare(args, .6, 2)


def test_empty_batch():
    compare(data(n=0), .1, 3)


def test_strided_float32():
    compare(data(n=13, d=8, c=29, dtype=torch.float32, strided=True), .3, 5)


def test_degenerate_vocabulary():
    compare(data(n=5, c=1), .2, 4)
    compare(data(n=1, c=2), .9, 7)


def test_large_logits():
    args = data(n=11, c=17)
    with torch.no_grad():
        args[1].mul_(350.)
        args[2].fill_(10000.)
        args[2][::3] -= 20000.
    compare(args, .15, 4)


def test_first_order_gradcheck():
    x, w, b, t, a = data(3, 2, 4)
    assert torch.autograd.gradcheck(lambda *xs: fused_ce(*xs, t, a, .31, 3),
                                    (x, w, b), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_invalid_arguments():
    x, w, b, t, a = data()
    for target, weight, eps, block in [(t, a, .3, 0), (t, a, -.05, 2), (t, a, 1.2, 2),
                                       (t, -a, .1, 2), (t.new_full(t.shape, 13), a, .4, 4),
                                       (t.new_full(t.shape, -1), a, .4, 4)]:
        try:
            fused_ce(x, w, b, target, weight, eps, block)
        except ValueError:
            continue
        raise AssertionError('Expected ValueError')


def test_no_full_logits_or_saved_tiles():
    n, d, c = 53, 7, 251
    xs = data(n, d, c)
    inputs = {x.untyped_storage().data_ptr() for x in xs}
    saved = []

    class Guard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (list, tuple)) else (out,)):
                if isinstance(t, torch.Tensor):
                    assert t.numel() < n * c, t.shape
            return out

    def track(t):
        if t.untyped_storage().data_ptr() not in inputs:
            saved.append(t.numel())
        return t

    expected = reference(*xs, .15)
    with Guard(), torch.autograd.graph.saved_tensors_hooks(track, lambda t: t):
        loss = fused_ce(*xs, .15, 11)
        gradients = torch.autograd.grad(loss, xs[:3])
    assert sum(saved) <= 24 * n, saved
    torch.testing.assert_close(loss, expected, atol=2e-9, rtol=2e-9)
    for g, ref in zip(gradients, torch.autograd.grad(expected, xs[:3])):
        torch.testing.assert_close(g, ref, atol=2e-9, rtol=2e-9)
