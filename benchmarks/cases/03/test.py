import asyncio
import copy
from httpx import ASGITransport, AsyncClient
from soluzione import create_app


def row(t, i, tenant='a', kind='job', text='ok'):
    return {'ts': t, 'id': i, 'tenant': tenant, 'kind': kind, 'message': text, 'internal': 'secret'}


def public(*rows):
    return [{k: r[k] for k in ('ts', 'id', 'kind', 'message')} for r in rows]


class Feed:
    def __init__(self, data):
        self.data = iter(data)
        self.closed = self.read = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(0)
        value = next(self.data, None)
        if value is None:
            raise StopAsyncIteration
        if isinstance(value, Exception):
            raise value
        self.read += 1
        return value

    async def aclose(self):
        await asyncio.sleep(0)
        self.closed += 1


def get(data, path='', headers=None, status=200, after=None):
    calls, opened = [], []
    def scan(tenant, boundary):
        calls.append((tenant, boundary))
        if isinstance(data, Exception):
            raise data
        opened.append(Feed(data))
        return opened[-1]
    async def request():
        async with AsyncClient(transport=ASGITransport(app=create_app(scan)), base_url='http://test') as client:
            return await client.get('/events' + path, headers={'X-Tenant': 'a'} if headers is None else headers)
    res = asyncio.run(request())
    assert res.status_code == status, res.status_code
    if status == 422:
        assert calls == []
        return
    assert calls == [('a', after)] and all(f.closed == 1 for f in opened)
    return res.json()


def test_defaults_and_redaction():
    data = [row(100, n) for n in range(32)]
    snapshot = copy.deepcopy(data)
    assert get(data) == {'items': public(*data[:20]), 'next': '100:19'}
    assert data == snapshot


def test_empty_and_exact_limit():
    assert get([]) == {'items': [], 'next': None}
    data = [row(8, 0), row(8, 3), row(8, 3), row(4, 8, tenant='b')]
    assert get(data, '?limit=2') == {'items': public(*data[:2]), 'next': None}


def test_mixed_cursor_order():
    data = [row(7, 0), row(6, 2), row(6, 5), row(6, 7), row(5, 0), row(2, 1)]
    assert get(data, '?after=6%3A5&limit=2', after=(6, 5)) == {'items': public(*data[3:5]), 'next': '5:0'}


def test_filter_before_deduplication():
    data = [row(3, 0, 'b'), row(3, 0, kind='other'), row(3, 0), row(3, 0, text='second'),
            row(2, 9, kind='alert'), row(1, 0, 'b')]
    assert get(data, '?kind=alert&kind=job&kind=job') == {'items': public(data[2], data[4]), 'next': None}


def test_lookahead_and_close():
    data = [row(3, 0), row(3, 0), row(3, 2, 'b'), row(1, 5), AssertionError('overread')]
    assert get(data, '?limit=1') == {'items': public(data[0]), 'next': '3:0'}


def test_invalid_headers():
    for h in [{}, {'X-Tenant': ''}, {'X-Tenant': 'Upper'}, {'X-Tenant': 'a' * 17},
              [('x-tenant', 'a'), ('X-Tenant', 'a')], {'X-Tenant': 'a,b'}]:
        get([], headers=h, status=422)


def test_invalid_parameters():
    for query in ('limit=', 'limit=0', 'limit=51', 'limit=03', 'limit=%2B2', 'limit=2&limit=2',
                  'after=1:2&after=1:2', 'after=2147483648:0', 'after=0:00', 'after=', 'after=1:1:2',
                  'after=1:-1', 'after=1:%D9%A1', 'kind=job&kind=', 'limit=1.0', 'kind=A', 'other=2'):
        get([], '?' + query, status=422)


def test_timeout():
    for data in (TimeoutError('sensitive'), [row(9, 0), TimeoutError('sensitive')]):
        assert get(data, status=503) == {'detail': 'source unavailable'}


def test_invalid_rows_do_not_trigger_pagination():
    data = [row(0, 0, text='è ora'), row(0, 1, 'b'), row(0, 2, kind='x')]
    assert get(data, '?limit=1&kind=job&after=2147483647:0', after=(2147483647, 0)) == {
        'items': public(data[0]), 'next': None}


def test_concurrent_tenants():
    opened = []
    def scan(tenant, after):
        opened.append(Feed([row(3, 1, 'a', text='first'), row(3, 1, 'b', text='second')]))
        return opened[-1]
    async def main():
        async with AsyncClient(transport=ASGITransport(app=create_app(scan)), base_url='http://test') as c:
            return await asyncio.gather(*(c.get('/events', headers={'X-Tenant': t}) for t in 'ab' * 8))
    responses = asyncio.run(main())
    assert len(opened) == 16 and all(f.closed == 1 for f in opened)
    assert [r.json()['items'][0]['message'] for r in responses] == ['first', 'second'] * 8
