import numpy as np
import tensorflow as tf
from soluzione import segment_attention as pool


def spec(dtype):
    return [tf.TensorSpec([None, None], dtype), tf.TensorSpec([None, None, None], dtype),
            tf.TensorSpec([None], tf.int32), tf.TensorSpec([None, None], tf.bool), tf.TensorSpec([], tf.int32)]


def data(n=13, h=3, d=4, g=5, dtype=tf.float64, seed=7):
    rng = np.random.default_rng(seed)
    return (tf.constant(rng.normal(size=(n, h)), dtype), tf.constant(rng.normal(size=(n, h, d)), dtype),
            tf.constant(rng.integers(-1, g, n), tf.int32), tf.constant(rng.random((n, h)) > .38),
            tf.constant(g, tf.int32))


def oracle(s, v, ids, valid, groups):
    a, b = s.numpy(), v.numpy()
    n, h, d = b.shape
    p = np.zeros((int(groups), h, d), dtype=b.dtype)
    w = np.zeros_like(a)
    z = np.zeros(p.shape[:2], dtype=b.dtype)
    for i in range(len(p)):
        for j in range(h):
            m = (ids.numpy() == i) & valid.numpy()[:, j]
            if m.any():
                x = a[m, j]
                e = np.exp(x - x.max())
                w[m, j] = e / e.sum()
                p[i, j] = (b[m, j] * w[m, j, None]).sum(0)
                z[i, j] = x.max() + np.log(e.sum())
    return p, w, z


def check(args, fn=pool):
    got = fn(*args)
    assert len(got) == 3
    tol = 2e-5 if args[0].dtype == tf.float32 else 2e-10
    for actual, expected in zip(got, oracle(*args)):
        assert actual.dtype == args[0].dtype and actual.shape == expected.shape
        assert np.isfinite(actual.numpy()).all()
        np.testing.assert_allclose(actual.numpy(), expected, rtol=tol, atol=tol)
    return got


def test_unsorted():
    check(data(39, 5, 6, 8))


def test_padding_and_empty_heads():
    s, v, ids, valid, g = data(7, 3, 5, 12)
    valid = tf.concat([valid[:, :2], tf.zeros((7, 1), tf.bool)], 1)
    p, w, z = check((s, v, ids, valid, g))
    assert not np.any(p[:, 2]) and not np.any(z[:, 2]) and not np.any(w[:, 2])


def test_nonfinite_masked():
    s, v, ids, valid, g = data(47)
    keep = (ids[:, None] >= 0) & valid
    check((tf.where(keep, s, float('nan')), tf.where(keep[:, :, None], v, float('inf')), ids, valid, g))


def test_extreme_scores():
    s, v, ids, valid, g = data(120, 4, 2, 6, tf.float32)
    check((tf.sign(s) * 10000 + tf.round(s), v, ids, valid, g))


def test_zero_rows():
    for g in (0, 7):
        check(data(0, 2, 3, g))


def test_zero_groups():
    args = data(11, 3, 1, 0)
    check(args, tf.function(pool, input_signature=spec(tf.float64)))


def test_one_graph():
    f = tf.function(pool, input_signature=spec(tf.float32))
    for n, h, d, g in [(33, 2, 4, 12), (57, 8, 3, 9), (0, 1, 7, 3)]:
        check(data(n, h, d, g, tf.float32), f)
    assert f.experimental_get_tracing_count() == 1
    graph = f.get_concrete_function().graph.as_graph_def()
    nodes = list(graph.node) + [n for f in graph.library.function for n in f.node_def]
    assert not any('PyFunc' in n.op or n.op == 'OneHot' for n in nodes)


def derivatives(ties):
    s, v, ids, valid, g = data(37, 3, 4, 4)
    if ties:
        s = tf.round(s)
    keep = (ids[:, None] >= 0) & valid
    s = tf.where(keep, s, float('nan'))
    v = tf.where(keep[:, :, None], v, float('nan'))
    p0, w0, z0 = oracle(s, v, ids, valid, g)
    rng = np.random.default_rng(998)
    a, b, c = [rng.normal(size=x.shape) for x in (p0, w0, z0)]
    with tf.GradientTape() as tape:
        tape.watch([s, v])
        p, w, z = pool(s, v, ids, valid, g)
        objective = tf.reduce_sum(a * p) + tf.reduce_sum(b * w) + tf.reduce_sum(c * z)
    ds, dv = tape.gradient(objective, [s, v])
    ds, dv = tf.convert_to_tensor(ds).numpy(), tf.convert_to_tensor(dv).numpy()
    expected_s, expected_v = np.zeros_like(ds), np.zeros_like(dv)
    for i, j in zip(*np.where(keep.numpy())):
        k = ids.numpy()[i]
        same = ids.numpy() == k
        correction = np.sum(b[same, j] * w0[same, j])
        expected_s[i, j] = w0[i, j] * (
            np.dot(v.numpy()[i, j] - p0[k, j], a[k, j]) + b[i, j] - correction + c[k, j])
        expected_v[i, j] = w0[i, j] * a[k, j]
    for got, want in [(ds, expected_s), (dv, expected_v)]:
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, want, atol=1e-9, rtol=1e-9)


def test_gradients():
    derivatives(False)


def test_tied_maxima():
    derivatives(True)


def test_many_segments():
    n = 12000
    ids = tf.range(n - 1, -1, -1, dtype=tf.int32)
    p, w, z = pool(tf.zeros([n, 2]), tf.ones([n, 2, 2]), ids,
                   tf.ones([n, 2], tf.bool), tf.constant(n))
    assert p.shape == (n, 2, 2)
    assert np.all(p.numpy() == 1) and np.all(w.numpy() == 1) and np.all(z.numpy() == 0)
