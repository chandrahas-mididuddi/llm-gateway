import pytest

from llm_gateway.budgets import BudgetExceeded, BudgetStore, UnknownKey
from llm_gateway.models import ApiKey


@pytest.fixture()
def store():
    return BudgetStore([
        ApiKey(key="k1", project="p1", budget_usd=1.0),
        ApiKey(key="k0", project="p0", budget_usd=0.0),
    ])


def test_authenticate_known_key(store):
    key = store.authenticate("k1")
    assert key.project == "p1"
    assert key.remaining_usd == 1.0


def test_authenticate_unknown_key(store):
    with pytest.raises(UnknownKey):
        store.authenticate("nope")


def test_charge_reduces_remaining(store):
    key = store.authenticate("k1")
    store.charge(key, 0.25)
    assert key.remaining_usd == 0.75
    assert key.used_usd == 0.25


def test_charge_over_budget_raises(store):
    key = store.authenticate("k1")
    with pytest.raises(BudgetExceeded, match="has \\$1.0000 left"):
        store.charge(key, 1.5)


def test_empty_budget_cannot_spend(store):
    key = store.authenticate("k0")
    with pytest.raises(BudgetExceeded):
        store.charge(key, 0.001)


def test_check_blocks_before_work(store):
    key = store.authenticate("k1")
    store.check(key, 0.5)
    with pytest.raises(BudgetExceeded):
        store.check(key, 2.0)
