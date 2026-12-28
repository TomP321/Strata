import numpy as np
import tensorflow as tf
from soluzione import MaskedMoments


def batch(seed=44, shape=(5, 6, 3), dtype=tf.float64):
    rng = np.random.default_rng(seed)
    return tf.constant(rng.normal(size=shape), dtype), tf.constant(rng.random(shape) > .3)


def stats(x, m):
    n = m.sum((0, 1))
    mean = np.where(m, x, 0).sum((0, 1)) / np.maximum(n, 1)
    m2 = np.where(m, (x - mean) ** 2, 0).sum((0, 1))
    return n, mean, m2


def norm(x, m, st, eps=1e-5, gamma=1, beta=0):
    n, mean, m2 = st
    var = np.where(n > 0, m2 / np.maximum(n, 1), 1.)
    return np.where(m, gamma * (x - mean) / np.sqrt(var + eps) + beta, 0.)


def state(layer):
    return [getattr(layer, name).numpy().copy() for name in ('count', 'mean', 'm2')]


def close(a, b, tol=1e-9):
    np.testing.assert_allclose(np.asarray(a), b, rtol=tol, atol=tol, equal_nan=False)


def test_weights_and_initial_state():
    l = MaskedMoments(dtype='float64')
    x, m = batch()
    y = l(x, m)
    assert y.dtype == tf.float64 and len(l.trainable_weights) == 2 and len(l.non_trainable_weights) == 3
    for v in (l.gamma, l.beta, l.mean, l.count, l.m2):
        assert tuple(v.shape) == (3,)
    close(l.gamma, np.ones(3))
    close(l.beta, np.zeros(3))
    close(state(l), np.zeros((3, 3)))
    close(y, np.where(m.numpy(), x.numpy() / np.sqrt(1 + 1e-5), 0))


def test_train_vs_frozen():
    l = MaskedMoments(dtype='float64', epsilon=.031)
    x, m = batch()
    st = stats(x.numpy(), m.numpy())
    close(l(x, m, training=True), norm(x.numpy(), m.numpy(), st, .031))
    close(state(l), st)
    u, v = batch(62)
    close(l(u, v, training=False), norm(u.numpy(), v.numpy(), st, .031))
    close(state(l), st)


def test_unequal_batches():
    l = MaskedMoments(dtype='float64')
    xs, ms = [], []
    for i, size in enumerate([8, 1, 21, 12, 3]):
        x, m = batch(i, (size, 1, 3))
        x = x + 7 * i
        xs.append(x.numpy())
        ms.append(m.numpy())
        close(l(x, m, training=True), norm(xs[-1], ms[-1], stats(xs[-1], ms[-1])))
        close(state(l), stats(np.concatenate(xs), np.concatenate(ms)))


def test_nonfinite_and_empty_channel():
    l = MaskedMoments(dtype='float64')
    x, m = batch()
    m = tf.concat([m[:, :, :2], tf.zeros_like(m[:, :, 2:])], axis=-1)
    x = tf.where(m, x, tf.constant(float('nan'), tf.float64))
    st = stats(x.numpy(), m.numpy())
    close(l(x, m, training=True), norm(x.numpy(), m.numpy(), st))
    close(state(l), st)
    x, m = batch(34)
    close(l(x, m), norm(x.numpy(), m.numpy(), st))


def test_empty_batch_no_update():
    l = MaskedMoments(dtype='float64')
    l(*batch(), training=True)
    prev = state(l)
    for shape in ((0, 3, 3), (2, 0, 3), (5, 1, 3)):
        u = tf.fill(shape, tf.constant(np.inf, tf.float64))
        y = l(u, tf.zeros(shape, tf.bool), training=True)
        assert tuple(y.shape) == shape
        close(y, np.zeros(shape))
        close(state(l), prev, 0)


def test_stability_large_offset():
    l = MaskedMoments(dtype='float64')
    xs, ms = [], []
    for i in range(4):
        x, m = batch(4 + i)
        x = x * .01 + 1.e7
        xs.append(x.numpy())
        ms.append(m.numpy())
        l(x, m, training=True)
    expected = stats(np.concatenate(xs), np.concatenate(ms))
    close(state(l)[2], expected[2], 2e-8)
    np.testing.assert_allclose(state(l)[1], expected[1], rtol=0, atol=1e-8)


def test_affine_and_singletons():
    l = MaskedMoments(dtype='float32')
    x, _ = batch(12, (1, 1, 3), tf.float32)
    m = tf.constant([[[True, False, True]]])
    l(x, m)
    l.gamma.assign([1., 2., 3.])
    l.beta.assign([8., 7., 6.])
    close(l(x, m, training=True), [[[8., 0., 6.]]], 1e-5)
    close(state(l)[0], [1, 0, 1])


def test_dynamic_training():
    l = MaskedMoments(dtype='float32')
    l(*batch(dtype=tf.float32))
    @tf.function(input_signature=[tf.TensorSpec([None, None, 3], tf.float32),
                                  tf.TensorSpec([None, None, 3], tf.bool), tf.TensorSpec([], tf.bool)])
    def predict(x, m, training):
        return l(x, m, training=training)
    x, m = batch(13, (2, 4, 3), tf.float32)
    st = stats(x.numpy(), m.numpy())
    close(predict(x, m, tf.constant(True)), norm(x.numpy(), m.numpy(), st), 1e-4)
    for shape in [(1, 3, 3), (4, 5, 3)]:
        u, v = batch(27, shape, tf.float32)
        close(predict(u, v, tf.constant(False)), norm(u.numpy(), v.numpy(), st), 1e-4)
    close(state(l), st, 1e-4)
    assert predict.experimental_get_tracing_count() == 1


def test_gradients():
    l = MaskedMoments(dtype='float64', epsilon=.05)
    x, m = batch(74)
    x = tf.where(m, x, tf.constant(np.nan, tf.float64))
    a = tf.reshape(tf.linspace(tf.constant(-1., tf.float64), tf.constant(2., tf.float64), 90), x.shape)
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = l(x, m, training=True)
        loss = tf.reduce_sum(a * y)
    dx, dg, db = tape.gradient(loss, [x, l.gamma, l.beta])
    n, mean, m2 = stats(x.numpy(), m.numpy())
    u = norm(x.numpy(), m.numpy(), (n, mean, m2), .05)
    vals = np.where(m.numpy(), a.numpy(), 0.)
    g = (vals * u).sum((0, 1))
    b = vals.sum((0, 1))
    expected = np.where(m.numpy(), (vals - b / n - u * g / n) / np.sqrt(m2 / n + .05), 0.)
    close(dx, expected, 3e-8)
    close(dg, g, 3e-8)
    close(db, b, 3e-8)


def test_serialization_and_isolation():
    l = MaskedMoments(dtype='float64', epsilon=.21, name='stat')
    x, m = batch()
    l(x, m, training=True)
    config = tf.keras.layers.serialize(l)
    clone = tf.keras.layers.deserialize(config)
    assert isinstance(clone, MaskedMoments) and clone.name == 'stat' and clone.compute_dtype == 'float64'
    assert abs(float(clone.get_config()['epsilon']) - .21) < 1e-8
    clone(x, m)
    clone.set_weights(l.get_weights())
    close(state(clone), state(l), 0)
    close(clone(x, m), l(x, m))
    clone(x, m, training=True)
    close(state(l), stats(x.numpy(), m.numpy()))
