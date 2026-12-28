from django.conf import settings
settings.configure(INSTALLED_APPS=['django.contrib.contenttypes'],
                   DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}},
                   SECRET_KEY='fixture', DEFAULT_AUTO_FIELD='django.db.models.AutoField')
import django
django.setup()
from django.db import models, connection
from django.test.utils import CaptureQueriesContext
from soluzione import report


class Base(models.Model):
    class Meta:
        app_label = 'contenttypes'
        abstract = True
        ordering = ['-pk']


class Customer(Base):
    tenant = models.CharField(max_length=16, default='n')
    active = models.BooleanField(default=True)


class Invoice(Base):
    customer = models.ForeignKey(Customer, on_delete=models.CASCADE, related_name='invoices')
    state = models.CharField(max_length=16, default='issued')
    issued_at = models.IntegerField(default=11)
    gross = models.BigIntegerField(default=100)


class Payment(Base):
    invoice = models.ForeignKey(Invoice, on_delete=models.CASCADE, related_name='payments')
    state = models.CharField(max_length=16, default='captured')
    at = models.IntegerField(default=11)
    amount = models.BigIntegerField()


class Refund(Base):
    invoice = models.ForeignKey(Invoice, on_delete=models.CASCADE, related_name='refunds')
    state = models.CharField(max_length=16, default='sent')
    at = models.IntegerField(default=11)
    amount = models.BigIntegerField()


tables = Customer, Invoice, Payment, Refund
with connection.schema_editor() as editor:
    for model in tables:
        editor.create_model(model)


def client(**kw):
    return Customer.objects.create(**kw)


def bill(c, gross=100, **kw):
    return Invoice.objects.create(customer=c, gross=gross, **kw)


def query():
    with CaptureQueriesContext(connection) as calls:
        qs = report(*tables, 'n', 10, 20)
        assert isinstance(qs, models.QuerySet) and qs.model is Customer
    assert len(calls) == 0
    return qs


def rows(qs=None):
    if qs is None:
        qs = query()
    with CaptureQueriesContext(connection) as calls:
        data = [(c.pk, c.invoice_count, c.billed, c.net_cash, c.outstanding, c.last_invoice) for c in qs]
    assert len(calls) == 1 and calls[0]['sql'].strip().upper().startswith('SELECT')
    return data


def test_empty_and_lazy():
    qs = query()
    a = client()
    assert rows(qs) == [(a.pk, 0, 0, 0, 0, None)]


def test_tenant_filter():
    bill(client(tenant='s'))
    bill(client(active=False))
    c = client()
    i = bill(c)
    assert rows() == [(c.pk, 1, 100, 0, 100, i.pk)]


def test_half_open_window():
    c = client()
    for t in (9, 20, 42):
        bill(c, issued_at=t)
    bill(c, state='void')
    bill(c, issued_at=10)
    i = bill(c, issued_at=19)
    assert rows() == [(c.pk, 2, 200, 0, 200, i.pk)]


def test_cartesian_product():
    c = client()
    i = bill(c, 1000)
    for n in (30, 30, 70):
        Payment.objects.create(invoice=i, amount=n)
    for n in (5, 5):
        Refund.objects.create(invoice=i, amount=n)
    assert rows() == [(c.pk, 1, 1000, 120, 880, i.pk)]


def test_per_invoice_floor():
    c = client()
    i, j = bill(c), bill(c)
    Payment.objects.create(invoice=i, amount=350)
    Refund.objects.create(invoice=j, amount=50)
    assert rows() == [(c.pk, 2, 200, 300, 150, j.pk)]


def test_status_cutoff_and_negative_cash():
    c = client()
    i = bill(c, 5)
    Payment.objects.create(invoice=i, amount=40, at=20)
    Payment.objects.create(invoice=i, amount=20, state='cancelled')
    Payment.objects.create(invoice=i, amount=3, at=0)
    Refund.objects.create(invoice=i, amount=30, at=19)
    Refund.objects.create(invoice=i, amount=11, at=20)
    Refund.objects.create(invoice=i, amount=50, state='queued')
    assert rows() == [(c.pk, 1, 5, -27, 32, i.pk)]


def test_order_and_latest_tie():
    a, b, c = client(), client(), client()
    bill(a, 50, issued_at=16)
    last = bill(a, 25, issued_at=16)
    bill(a, 25, issued_at=11)
    j = bill(b)
    k = bill(c, 150)
    assert rows() == [(c.pk, 1, 150, 0, 150, k.pk), (a.pk, 3, 100, 0, 100, last.pk),
                      (b.pk, 1, 100, 0, 100, j.pk)]


def test_composable():
    a, b = client(), client()
    bill(a, 400)
    i = bill(b)
    qs = query().filter(outstanding__gte=50, billed__lt=200).order_by('last_invoice')
    assert rows(qs) == [(b.pk, 1, 100, 0, 100, i.pk)]


def test_large_integers():
    a = client()
    i = bill(a, 2 ** 56 + 1)
    Payment.objects.create(invoice=i, amount=2 ** 56 - 2)
    assert rows() == [(a.pk, 1, 2 ** 56 + 1, 2 ** 56 - 2, 3, i.pk)]


def test_batch_one_query():
    import random
    gen = random.Random(117)
    expected = []
    for _ in range(75):
        c = client()
        n, total, cash, debt, last = gen.randrange(6), 0, 0, 0, None
        for _ in range(n):
            gross = gen.randrange(50)
            i = bill(c, gross)
            last = i.pk
            total += gross
            part = 0
            for m, sign in ((Payment, 1), (Refund, -1)):
                for _ in range(gen.randrange(5)):
                    value = gen.randrange(50)
                    m.objects.create(invoice=i, amount=value)
                    part += sign * value
            cash += part
            debt += max(gross - part, 0)
        expected.append((c.pk, n, total, cash, debt, last))
    assert rows() == sorted(expected, key=lambda x: (-x[4], x[0]))
