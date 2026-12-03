"""Token budgets per API key. A key has a dollar budget; every request
charges its estimated cost against it. When the remaining budget cannot
cover even a small request, the gateway refuses with a clear error
instead of letting the bill grow.
"""

from __future__ import annotations

from .models import ApiKey


class BudgetExceeded(Exception):
    pass


class UnknownKey(Exception):
    pass


class BudgetStore:
    def __init__(self, keys: list[ApiKey]):
        self._keys = {key.key: key for key in keys}

    def authenticate(self, key: str) -> ApiKey:
        record = self._keys.get(key)
        if record is None:
            raise UnknownKey("unknown API key")
        return record

    def charge(self, key: ApiKey, cost_usd: float) -> ApiKey:
        if cost_usd > key.remaining_usd:
            raise BudgetExceeded(
                f"project {key.project!r} has ${key.remaining_usd:.4f} left; "
                f"this request would cost about ${cost_usd:.4f}"
            )
        key.used_usd = round(key.used_usd + cost_usd, 6)
        return key

    def check(self, key: ApiKey, estimated_cost_usd: float) -> None:
        if estimated_cost_usd > key.remaining_usd:
            raise BudgetExceeded(
                f"project {key.project!r} has ${key.remaining_usd:.4f} left; "
                f"estimated cost ${estimated_cost_usd:.4f}"
            )
