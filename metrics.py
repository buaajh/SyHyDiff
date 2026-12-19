"""Mission and background traffic metrics for the SyHyDiff benchmark."""

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev


def evaluate(folder: Path) -> dict:
    """Score one episode. Mission times are relative to the simulation start."""
    folder = Path(folder)
    case = json.loads((folder / "case.json").read_bytes())
    result = json.loads((folder / "result.json").read_bytes())
    stats = ET.parse(folder / "statistics.xml").getroot()
    horizon = case["seconds"]
    if any(case[k] != result[k] for k in ("network", "seed", "seconds")):
        raise ValueError(f"Episode and scenario differ in {folder}")
    if float(stats.find("performance").get("duration")) != horizon:
        raise ValueError(f"Incomplete simulation in {folder}")

    missions = result["missions"]
    refs = case["free_flow_s"]
    ids = {m["id"] for m in missions}
    if len(ids) != len(missions) or ids != set(refs) or ids != {m["id"] for m in case["missions"]}:
        raise ValueError(f"Missing or duplicate mission IDs in {folder}")
    arrived = completed = 0
    ratios, responses = [], []
    for m in missions:
        start, scene = m["release"], m["scene_time"]
        end = m["home_time"] if m["roundtrip"] else scene
        arrived += scene is not None
        completed += end is not None
        # Censor unfinished responses and missions at the episode boundary.
        responses.append((scene if scene is not None else horizon) - start)
        elapsed = (end if end is not None else horizon) - start
        ratios.append(elapsed / refs[m["id"]])

    # Include all inserted background vehicles, even if still en route.
    durations, waits = [], []
    inserted = 0
    for trip in ET.parse(folder / "tripinfo.xml").iterfind("tripinfo"):
        if float(trip.attrib["depart"]) < 0:
            continue
        inserted += 1
        if trip.attrib["id"] not in ids:
            durations.append(float(trip.attrib["duration"]))
            waits.append(float(trip.attrib["waitingTime"]))
    if inserted != int(stats.find("vehicles").get("inserted")):
        raise ValueError(f"Incomplete trip information in {folder}")
    return dict(
        network=case["network"],
        seed=case["seed"],
        arrived=arrived,
        completed=completed,
        released=len(missions),
        NCT=fmean(ratios),
        RT=fmean(responses),
        ATT=fmean(durations),
        AWT=fmean(waits),
    )


def summarize(rows) -> list[dict]:
    """Sum mission counts and weight episodes equally within each network."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["network"]].append(row)
    output = []
    for network, runs in sorted(groups.items()):
        if len({r["seed"] for r in runs}) != len(runs):
            raise ValueError(f"Duplicate seeds for {network}")
        record = dict(network=network, runs=len(runs))
        for key in ("arrived", "completed", "released"):
            record[key] = sum(r[key] for r in runs)
        for key in ("NCT", "RT", "ATT", "AWT"):
            values = [r[key] for r in runs]
            record[key] = fmean(values)
            record[key + "_sd"] = stdev(values) if len(values) > 1 else None
        output.append(record)
    return output
