"""Record physical lamp intervals after all commands and immediately before each SUMO step."""

import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from itertools import combinations
from unittest.mock import patch


def intervals_summary(intervals):
    lengths = [end - start for start, end in intervals]
    return dict(
        max_all_red_s=max(lengths, default=0),
        all_red_events=len(lengths),
        all_red_seconds=sum(lengths),
        all_red_intervals=intervals,
    )


def boolean_runs(flags):
    runs = []
    for now, active in enumerate(flags):
        if not active:
            continue
        if runs and runs[-1][1] == now:
            runs[-1][1] += 1
        else:
            runs.append([now, now + 1])
    return runs


def save(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


@contextmanager
def observe_lamps(dest):
    from .red_limit import RedLimitGuard
    from .sumo_run import Signals

    observe = RedLimitGuard.observe
    frames, radio_groups = [], defaultdict(list)
    original_init = Signals.__init__

    def configure(signals, *args, **kwargs):
        original_init(signals, *args, **kwargs)
        for tls in signals.greens:
            radio_groups[signals.roads.radio[tls]].append(tls)

    def record(guard, now, actual):
        if now != len(frames):
            raise ValueError(f"Nonconsecutive lamp observation at {now}")
        answer = observe(guard, now, actual)
        frames.append(dict(actual))
        return answer

    with ExitStack() as stack:
        stack.enter_context(patch.object(Signals, "__init__", configure))
        stack.enter_context(patch.object(RedLimitGuard, "observe", record))
        yield
    if len(frames) != 3600:
        raise ValueError("Expected 3600 actual lamp observations")
    by_tls, red = {}, {}
    for tls in sorted(frames[0]):
        states = []
        flags = []
        for now, frame in enumerate(frames):
            state = frame[tls]
            flags.append(bool(state) and all(lamp in "rR" for lamp in state))
            if states and states[-1][2] == state:
                states[-1][1] = now + 1
            else:
                states.append([now, now + 1, state])
        red[tls] = flags
        by_tls[tls] = dict(**intervals_summary(boolean_runs(flags)), states=states)
    pairs = {}
    for group, lights in radio_groups.items():
        for a, b in combinations(sorted(lights), 2):
            runs = boolean_runs(u and v for u, v in zip(red[a], red[b]))
            pairs[f"{a}|{b}"] = dict(**intervals_summary(runs), rsu=group)
    any_two = boolean_runs(sum(flags) >= 2 for flags in zip(*red.values()))
    save(
        dest / "clearance_audit.json",
        dict(
            schema=1,
            observed_seconds=len(frames),
            mode="fixed",
            clock="simulation seconds from start; intervals [start,end); lamp states after all commands",
            all_red="every lamp is r/R",
            by_tls=by_tls,
            pairs=pairs,
            any_two=intervals_summary(any_two),
        ),
    )


def label_result(dest):
    """Record the fixed signal transition timing used in the episode."""
    result_path = dest / "result.json"
    result = json.loads(result_path.read_text(encoding="utf8"))
    result["transition_policy"] = dict(
        mode="fixed",
        yellow_s=result["settings"]["yellow"],
        all_red_s=result["settings"]["all_red"],
        waits_for_internal_lane_occupancy=False,
        red_guard_budget_s=result["red_audit"]["assumed_clearance_s"],
    )
    save(result_path, result)
