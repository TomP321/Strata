import asyncio
import httpx
from soluzione import create_app

DEFAULT = {'name': 'work', 'values': [2, 1]}


class Jobs:
    def __init__(self):
        self.now = 0
        self.calls = []
        self.ready = asyncio.Event()
        self.gate = asyncio.Event()
        self.gate.set()
        self.fail = False
        self.last = None

    async def run(self, tenant, name, values):
        assert isinstance(values, tuple)
        self.calls.append((tenant, name, values))
        idx = len(self.calls)
        self.ready.set()
        await self.gate.wait()
        if self.fail:
            raise OSError('secret')
        if name == 'none':
            return None
        self.last = {'call': idx, 'values': list(values)}
        return self.last

    def app(self):
        return create_app(self.run, lambda: self.now, 5, 2)


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test')


async def send(c, key='k', body=DEFAULT, tenant='a', code=200):
    r = await c.post('/jobs', headers={'X-Tenant': tenant, 'Idempotency-Key': key}, json=body)
    assert r.status_code == code, r.status_code
    if code == 200:
        assert set(r.json()) == {'result'}
        return r.json()['result']
    if code == 409:
        assert r.json() == {'detail': 'conflict'}
    if code == 503:
        assert r.json() == {'detail': 'unavailable'}


def scenario(f):
    async def main():
        j = Jobs()
        async with client(j.app()) as c:
            await asyncio.wait_for(f(j, c), 8)
    asyncio.run(main())


def test_strict_input():
    async def run(j, c):
        for body in [{}, {'name': '', 'values': [2]}, {**DEFAULT, 'extra': 1},
                     *[{**DEFAULT, 'values': v} for v in ([], [3, True], ['2'], [2.0], None)]]:
            await send(c, body=body, code=422)
        for headers in [{'X-Tenant': 'a'}, {'Idempotency-Key': 'id'}]:
            assert (await c.post('/jobs', headers=headers, json=DEFAULT)).status_code == 422
        await send(c, key='', code=422)
        await send(c, tenant='', code=422)
        assert not j.calls
    scenario(run)


def test_coalescing():
    async def run(j, c):
        j.gate.clear()
        ts = [asyncio.create_task(send(c)) for _ in range(24)]
        await j.ready.wait()
        await asyncio.sleep(.03)
        assert len(j.calls) == 1
        await asyncio.wait_for(send(c, body={**DEFAULT, 'values': [1, 2]}, code=409), 1)
        j.gate.set()
        answers = await asyncio.gather(*ts)
        assert answers == [{'call': 1, 'values': [2, 1]}] * 24 and len(j.calls) == 1
    scenario(run)


def test_ttl_starts_at_completion():
    async def run(j, c):
        j.gate.clear()
        t = asyncio.create_task(send(c))
        await j.ready.wait()
        j.now = 21
        j.gate.set()
        first = await t
        j.now = 25.9
        assert await send(c, body={'values': [2, 1], 'name': 'work'}) == first
        j.now = 26
        assert (await send(c, body={'values': [1], 'name': 'new'}))['call'] == 2
    scenario(run)


def test_lru_conflicts_do_not_touch():
    async def run(j, c):
        await send(c, 'a')
        await send(c, 'b')
        await send(c, 'a')
        await send(c, 'b', body={'name': 'other', 'values': [2, 1]}, code=409)
        await send(c, 'c')
        assert (await send(c, 'a'))['call'] == 1
        assert (await send(c, 'b'))['call'] == 4
    scenario(run)


def test_expired_before_eviction():
    async def run(j, c):
        await send(c, 'x')
        j.now = 2
        await send(c, 'y')
        j.now = 4
        await send(c, 'x')
        j.now = 5
        await send(c, 'z')
        assert (await send(c, 'y'))['call'] == 2
        assert len(j.calls) == 3
    scenario(run)


def test_concurrency_and_tenant():
    async def run(j, c):
        j.gate.clear()
        tasks = [asyncio.create_task(send(c, k, tenant=t)) for k, t in [('z', 'a'), ('z', 'b'), ('x', 'a')]]
        await j.ready.wait()
        for _ in range(100):
            if len(j.calls) == 3:
                break
            await asyncio.sleep(.005)
        assert len(j.calls) == 3
        duplicate = asyncio.create_task(send(c, 'z'))
        await asyncio.sleep(.03)
        assert len(j.calls) == 3
        j.gate.set()
        out = await asyncio.gather(*tasks, duplicate)
        assert out[0] == out[-1] and out[0] != out[1]
    scenario(run)


def test_cancel_one_client():
    async def run(j, c):
        j.gate.clear()
        first = asyncio.create_task(send(c))
        await j.ready.wait()
        second = asyncio.create_task(send(c))
        await asyncio.sleep(.03)
        first.cancel()
        await asyncio.sleep(.03)
        assert first.cancelled()
        j.gate.set()
        assert (await second)['call'] == 1 and len(j.calls) == 1
    scenario(run)


def test_orphaned_result():
    async def run(j, c):
        j.gate.clear()
        t = asyncio.create_task(send(c))
        await j.ready.wait()
        t.cancel()
        await asyncio.sleep(.03)
        assert t.cancelled()
        j.gate.set()
        await asyncio.sleep(.03)
        assert j.last is not None
        j.now = 3
        assert (await send(c))['call'] == 1
        j.now = 5
        assert (await send(c))['call'] == 2
    scenario(run)


def test_failure_retry():
    async def run(j, c):
        j.gate.clear()
        j.fail = True
        ts = [asyncio.create_task(send(c, code=503)) for _ in range(6)]
        await j.ready.wait()
        await asyncio.sleep(.03)
        j.gate.set()
        await asyncio.gather(*ts)
        j.fail = False
        assert (await send(c, body={'name': 'retry', 'values': [1]}))['call'] == 2
    scenario(run)


def test_snapshot_null_and_app_isolation():
    async def run(j, c):
        first = await send(c)
        j.last['values'].append(66)
        assert await send(c) == first
        body = {'name': 'none', 'values': [0]}
        for _ in range(2):
            assert await send(c, 'n', body=body) is None
        assert len(j.calls) == 2
        async with client(j.app()) as other:
            assert (await send(other))['call'] == 3
    scenario(run)
