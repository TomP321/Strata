from soluzione import incidents


def e(i, t, channel='a', kind='fail', tenant='A', user='u'):
    return (i, t, tenant, user, channel, kind)


def test_basic_cycle():
    assert incidents([], 2, 1) == []
    xs = [e(1, 0), e(2, 4, 'b'), e(3, 5, 'c'), e(4, 8, 'b', 'success')]
    assert incidents(iter(xs), 9, 2) == [('A', 'u', 2, 4, 4, 3, 3)]
    assert incidents(xs[:-1], 9, 2) == []


def test_duplicate_ids():
    xs = [e(0, 0), e(1, 1, 'a', 'success')]
    assert incidents(xs * 3, 2, 1) == [('A', 'u', 0, 1, 1, 1, 1)]
    for extra in [e(0, 0, user='b'), e(1, 2, 'a', 'success'), e(0, 0, 'c')]:
        try:
            incidents(iter(xs + [extra]), 2, 1)
        except ValueError:
            continue
        raise AssertionError('conflict')


def test_strict_lower_bound():
    xs = [e(0, 0), e(1, 1, 'b'), e(2, 10, 'b', 'success')]
    assert incidents(xs, 10, 2) == []
    assert incidents(xs, 11, 2) == [('A', 'u', 1, 2, 9, 2, 2)]


def test_peak_and_multiplicity():
    xs = [e(0, 0), e(1, 2, 'b'), e(2, 3, 'c'), e(3, 4), e(4, 7, 'b'),
          e(5, 8, 'a', 'success')]
    assert incidents(xs, 6, 2) == [('A', 'u', 1, 5, 6, 3, 3)]
    assert incidents([e(0, 0), e(1, 2), e(2, 3), e(3, 4, kind='success')], 6, 2) == []


def test_reopen_same_event():
    xs = [e(0, 0), e(1, 4, 'b'), e(2, 5, 'c'), e(3, 6, 'b', 'success')]
    assert incidents(xs, 5, 2) == [('A', 'u', 2, 3, 1, 2, 2)]


def test_reset_and_success_clear():
    xs = [e(0, 1), e(1, 2, 'p', 'reset'), e(2, 3, kind='success'), e(3, 4),
          e(4, 5, 'other', 'success'), e(5, 6, kind='success')]
    assert incidents(xs, 30, 1) == []


def test_tenants_and_ties():
    xs = [e(3, 5, kind='success'), e(2, 5), e(1, 5, user='v'),
          e(5, 5, kind='success', user='v'), e(3, 5, tenant='B'),
          e(4, 5, tenant='B', kind='success')]
    assert incidents(reversed(xs), 1, 1) == [
        ('A', 'u', 2, 3, 0, 1, 1), ('A', 'v', 1, 5, 0, 1, 1), ('B', 'u', 3, 4, 0, 1, 1)]


def test_bad_input():
    xs = [e(0, 1)]
    for r in [None, list(e(2, 3)), e(1, 1)[:-1], e(True, 0), e(1, -2), e(2, 2.5), e(0, True),
              e(2, 3, ''), e(2, 4, kind='unknown'), e(1, 2, tenant=[]), e(1, 2, user='')]:
        try:
            incidents(xs + [r], 3, 2)
        except ValueError:
            continue
        raise AssertionError('invalid record')
    for w, n in [(0, 1), (-1, 3), (2, False), (1.0, 3), (True, 1), (2, None)]:
        try:
            incidents([], w, n)
        except ValueError:
            continue
        raise AssertionError('invalid parameters')


def test_random_oracle():
    import random
    gen = random.Random(138)
    for _ in range(40):
        w, n = gen.randrange(1, 17), gen.randrange(1, 5)
        xs = [e(i, gen.randrange(40), str(gen.randrange(5)), gen.choice(['fail'] * 7 + ['reset', 'success', 'success']))
              for i in range(120)]
        history, current, expected = [], None, []
        for i, t, _, _, channel, kind in sorted(xs, key=lambda a: (a[1], a[0])):
            history = [pair for pair in history if t - pair[0] < w]
            seen = {key for _, key in history}
            if len(seen) < n:
                current = None
            if kind == 'fail':
                history.append((t, channel))
                seen.add(channel)
                if len(seen) >= n:
                    if current is None:
                        current = [i, t, len(seen)]
                    current[2] = max(len(seen), current[2])
            else:
                if kind == 'success' and current and channel in seen:
                    expected.append(('A', 'u', current[0], i, t - current[1], current[2], len(history)))
                history, current = [], None
        gen.shuffle(xs)
        before = list(xs)
        assert incidents(xs, w, n) == expected
        assert xs == before


def test_wide_window():
    xs = [e(i, i, str(i % 41)) for i in range(99999)] + [e(99999, 99999, '3', 'success')]
    assert incidents(reversed(xs), 100000, 30) == [('A', 'u', 29, 99999, 99970, 41, 99999)]
