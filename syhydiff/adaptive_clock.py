"""Time each decision including vehicle guidance when present."""

import json
from contextlib import contextmanager
from functools import wraps
from time import perf_counter_ns
from unittest.mock import patch


@contextmanager
def observe(dest):
    from .native_response import EarlyDischargeController

    rows = []
    original = EarlyDischargeController.decide

    @wraps(original)
    def timed(instance, obs):
        start = perf_counter_ns()
        result = original(instance, obs)
        elapsed = perf_counter_ns() - start
        vehicles = sum(1 for v in obs.vehicles if v.eligible)
        rows.append(dict(now=obs.now, tls=obs.id, vehicles=vehicles, joint_ns=elapsed))
        return result

    with patch.object(EarlyDischargeController, "decide", timed):
        yield
    log = {
        "schema": 1,
        "method": "SyHyDiff",
        "clock": "perf_counter_ns",
        "scope": "EarlyDischargeController.decide",
        "rows": rows,
    }
    target = dest / "decision_calls.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(log, allow_nan=False), encoding="utf8")
    temp.replace(target)
