from unittest.mock import patch
from django.conf import settings
settings.configure(INSTALLED_APPS=['django.contrib.contenttypes'],
                   DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}},
                   SECRET_KEY='fixture', DEFAULT_AUTO_FIELD='django.db.models.AutoField')
import django
django.setup()
from django.db import models, connection, transaction, IntegrityError
from django.test.utils import CaptureQueriesContext
from soluzione import reserve


class Tenant(models.Model):
    class Meta:
        app_label = 'contenttypes'


class Stock(models.Model):
    tenant = models.ForeignKey(Tenant, on_delete=models.CASCADE)
    sku = models.CharField(max_length=16)
    available = models.IntegerField()

    class Meta:
        app_label = 'contenttypes'
        unique_together = (('tenant', 'sku'),)
        ordering = ['-sku']


class Hold(models.Model):
    tenant = models.ForeignKey(Tenant, on_delete=models.CASCADE)
    key = models.CharField(max_length=64)
    payload = models.JSONField()

    class Meta:
        app_label = 'contenttypes'
        unique_together = (('tenant', 'key'),)


tables = Tenant, Stock, Hold
with connection.schema_editor() as editor:
    for m in tables:
        editor.create_model(m)
a, b = Tenant.objects.create(), Tenant.objects.create()
for t in (a, b):
    for sku in ('B', 'A'):
        Stock.objects.create(tenant=t, sku=sku, available=8)
events = []


def call(lines, key='same', tenant=a, notify=events.append):
    return reserve(*tables, tenant.pk, key, iter(lines), notify)


def stock(t=a):
    return list(Stock.objects.filter(tenant=t).order_by('sku').values_list('available', flat=True))


def fail(code, xs):
    try:
        call(xs)
    except ValueError as exc:
        assert exc.args == (code,)
    else:
        raise AssertionError(code)


def test_normalized():
    i, created = call([('B', 2), ('A', 1), ('B', 3)])
    assert created is True and events == [i] and stock() == [7, 3]
    assert Hold.objects.get(pk=i).payload == [['A', 1], ['B', 5]]


def test_replay_and_conflict():
    i, _ = call([('A', 8)])
    Stock.objects.filter(tenant=a).delete()
    with CaptureQueriesContext(connection) as calls:
        assert call([('A', 1), ('A', 7)]) == (i, False)
    assert all(Stock._meta.db_table not in line['sql'] for line in calls)
    fail('conflict', [('A', 7)])
    assert events == [i] and Hold.objects.count() == 1


def test_bad_input():
    for value in ([], [('A', True)], [('A', 0)], [('A', -1)], [('A', 1.0)], [('A', 2147483647), ('A', 1)],
                  [('A\n', 1)], [('Å', 1)], [('A' * 17, 1)], [('2A', 1)], [['A', 3]], [None], [('A',)], [('A', 2, 4)]):
        fail('invalid', value)
    def source():
        yield ('A', 1)
        raise ArithmeticError
    try:
        call(source())
    except ArithmeticError:
        pass
    else:
        raise AssertionError
    assert stock() == [8, 8] and not Hold.objects.exists() and not events


def test_error_precedence():
    fail('missing', [('A', 10), ('Z', 2)])
    fail('insufficient', [('A', 3), ('B', 6), ('B', 3)])
    assert not events and not Hold.objects.exists() and stock() == [8, 8]


def test_two_tenants():
    j, _ = call([('A', 1)])
    k, _ = call([('B', 4)], tenant=b)
    assert j != k and events == [j, k]
    assert stock() == [7, 8] and stock(b) == [8, 4]


def test_outer_commit():
    with transaction.atomic():
        with transaction.atomic():
            i, _ = call([('B', 1)])
            assert call([('B', 1)]) == (i, False)
        assert events == []
        j, _ = call([('B', 1)], key='second')
    assert events == [i, j] and stock() == [8, 6]


def test_rollback_and_db_error():
    with transaction.atomic():
        try:
            with transaction.atomic():
                call([('A', 2)])
                raise RuntimeError
        except RuntimeError:
            pass
        assert stock() == [8, 8] and not Hold.objects.exists()
        with connection.cursor() as c:
            c.execute('CREATE TRIGGER reject_hold AFTER INSERT ON contenttypes_hold '
                      'BEGIN SELECT RAISE(ABORT, "no hold"); END')
        try:
            call([('A', 1)])
        except IntegrityError:
            pass
        else:
            raise AssertionError
        assert stock() == [8, 8] and not Hold.objects.exists()
    assert not events


def test_notify_failure_after_commit():
    def notify(pk):
        assert not connection.in_atomic_block and Hold.objects.filter(pk=pk).exists()
        events.append(pk)
        raise OSError
    try:
        call([('B', 4)], notify=notify)
    except OSError:
        pass
    else:
        raise AssertionError
    assert stock() == [8, 4]
    assert call([('B', 4)]) == (events[0], False) and len(events) == 1


def test_lock_order():
    from django.db.models.sql.compiler import SQLCompiler
    original = SQLCompiler.execute_sql
    locked = []
    def record(compiler, *args, **kwargs):
        if compiler.query.select_for_update:
            locked.append((compiler.query.model, connection.in_atomic_block))
        return original(compiler, *args, **kwargs)
    with patch.object(SQLCompiler, 'execute_sql', record), CaptureQueriesContext(connection) as sql:
        call([('B', 4), ('A', 1)])
    queries = [x['sql'].upper() for x in sql if x['sql'].upper().startswith(('INSERT', 'UPDATE', 'SELECT', 'DELETE'))]
    assert Tenant._meta.db_table.upper() in queries[0]
    stock_reads = [q for q in queries if q.startswith('SELECT') and Stock._meta.db_table.upper() in q]
    assert len(stock_reads) == 1 and 'ORDER BY' in stock_reads[0] and 'SKU' in stock_reads[0].split('ORDER BY')[-1]
    assert 'DESC' not in stock_reads[0].split('ORDER BY')[-1]
    assert locked[0] == (Tenant, True) and (Stock, True) in locked


def test_bulk_budget():
    items = [(f'X{i:02}', 2) for i in range(48)]
    Stock.objects.bulk_create([Stock(tenant=a, sku=k, available=9) for k, _ in items])
    with CaptureQueriesContext(connection) as sql:
        i, created = call(reversed(items))
    assert created and events == [i]
    assert len([c for c in sql if c['sql'].upper().startswith(('SELECT', 'INSERT', 'UPDATE', 'DELETE'))]) <= 6
    assert Hold.objects.get(pk=i).payload == [list(pair) for pair in items]
    assert stock() == [8, 8] + [7] * 48
