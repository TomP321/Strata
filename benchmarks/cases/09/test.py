from soluzione import compile_policy

A = {'id': 'luca', 'tenant': 'north', 'roles': ['editor']}
R = {'owner': 'luca', 'tenant': 'north', 'kind': 'order'}
BASE = ('allow', 'read', 'order', 'tenant', ['id', 'value'])


def decide(roles, fields=('id', 'value'), actor=A, verb='read', resource=R):
    return compile_policy(roles)(actor, verb, resource, fields)


def test_deny_by_default():
    assert decide({'editor': ([], [])}) == ()
    assert decide({'editor': ([], [BASE])}, actor={**A, 'roles': []}) == ()
    assert decide({'editor': ([], [BASE])}, verb='delete') == ()
    assert decide({'editor': ([], [BASE])}, resource={**R, 'kind': 'other'}) == ()


def test_tenant_is_mandatory():
    p = {'editor': ([], [('allow', '*', '*', 'tenant', ['*'])])}
    assert decide(p, resource={**R, 'tenant': 'south'}) == ()
    assert decide(p, actor={**A, 'tenant': 'north\n'}) == ()
    assert decide(p, actor={**A, 'roles': ['editor', 'ghost']}) == ()
    assert decide(p, actor={**A, 'unrelated': True}) == ('id', 'value')


def test_deny_dominates_inheritance():
    p = {'editor': (['a', 'b'], [BASE]), 'a': (['root'], []),
         'b': (['root'], [('allow', '*', '*', 'tenant', ['*'])]),
         'root': ([], [('deny', '*', '*', 'tenant', ['value'])])}
    assert decide(p, ['value', 'id', 'value', 'label']) == ('id', 'label')
    p['block'] = ([], [('deny', 'read', '*', 'tenant', ['*'])])
    assert decide(p, actor={**A, 'roles': ['editor', 'block']}) == ()


def test_owner_scope():
    p = {'editor': ([], [BASE, ('deny', 'read', '*', 'owner', ['id']),
                         ('allow', '*', 'order', 'owner', ['note'])])}
    assert decide(p, ['id', 'note', 'value']) == ('note', 'value')
    assert decide(p, ['id', 'note', 'value'], resource={**R, 'owner': 'sara'}) == ('id', 'value')


def test_stream_and_order():
    p = {'editor': ([], [BASE])}
    assert decide(p, iter(['value', 'extra', 'value', 'id'])) == ('value', 'id')
    def bad():
        yield 'id'
        raise RuntimeError
    assert decide(p, bad()) == ()
    for fields in ('id', ['id', 'Bad'], ['id', []], {'id': 4}, {'id'}, None):
        assert decide(p, fields) == ()


def test_malformed_request():
    f = compile_policy({'editor': ([], [BASE])})
    for field in A:
        assert f({k: v for k, v in A.items() if k != field}, 'read', R, ['id']) == ()
    for field in R:
        assert f(A, 'read', {k: v for k, v in R.items() if k != field}, ['id']) == ()
    for val in [1, [], None, 'é', 'a' * 33, 'read\n', '*']:
        assert f(A, val, R, ['id']) == ()
        assert f({**A, 'id': val}, 'read', R, ['id']) == ()
    assert f({**A, 'roles': ['editor', []]}, 'read', R, ['id']) == ()


def test_bad_policy():
    bad = [None, [], {'x': ([], [])[:1]}, {'x': ([], 'bad')}, {'x': (['missing'], [])},
           {'x': ([], [None])}, {'x': ([], [(1, 'read', '*', 'owner', ['id'])])}]
    for item in (('allow', 'bad!', 'order', 'tenant', ['*']),
                 ('allow', 'read', '*', 'any', ['id']), ('allow', '*', '*', 'tenant', []),
                 ('deny', '*', '*', 'owner', ['*', 'id']), ('allow', '*', '*', 'tenant', 'id')):
        bad.append({'x': ([], [item])})
    for policy in bad:
        try:
            compile_policy(policy)
        except ValueError:
            continue
        raise AssertionError('policy accepted')


def test_cycle_anywhere():
    for graph in [{'a': (['a'], [])}, {'a': (['b'], []), 'b': (['c'], []), 'c': (['a'], [])}]:
        try:
            compile_policy({'editor': ([], [BASE]), **graph})
        except ValueError:
            continue
        raise AssertionError('cycle accepted')


def test_snapshot():
    fields = ['id']
    rules = [('allow', 'read', '*', 'tenant', fields)]
    p = {'editor': (['parent'], []), 'parent': ([], rules)}
    f = compile_policy(p)
    fields.append('value')
    rules.clear()
    p['editor'][0].clear()
    p.clear()
    assert f(A, 'read', R, ['value', 'id']) == ('id',)


def test_deep_shared_dag():
    n = 5000
    p = {f'r{i}': ([f'r{j}' for j in (i + 1, i + 2) if j < n],
                   [('allow', 'read', '*', 'owner', [f'f{i}'])]) for i in range(n)}
    p['editor'] = (['r0', 'r0'], [])
    wanted = tuple(f'f{i}' for i in reversed(range(n)))
    assert decide(p, iter(wanted)) == wanted
