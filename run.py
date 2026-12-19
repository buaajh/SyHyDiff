"""Run the published SyHyDiff experiments using the supplied weights and SUMO inputs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from metrics import evaluate, summarize
from syhydiff.native_inputs import BINARY, ROOT, SUMO, checksum, validate_sumo

NETWORKS = ("grid", "ing", "nanshan")
SEEDS = range(8791, 8801)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inputs(road, seed):
    base = ROOT / "scenarios" / road
    source = base / "cases" / f"{seed}.json"
    case = json.loads(source.read_bytes())
    if (case["network"], case["seed"], case["seconds"]) != (road, seed, 3600):
        raise ValueError(f"Unexpected scenario in {source}")
    if not {m["id"] for m in case["missions"]} == set(case["free_flow_s"]):
        raise ValueError(f"Missing free-flow times in {source}")
    weights = ROOT / "weights" / f"{road}.pt"
    hashes = json.loads((ROOT / "weights" / "sha256.json").read_bytes())
    if checksum(weights) != hashes[road]:
        raise ValueError(f"Checkpoint mismatch for {road}")
    return source, case, weights


def check_installation(roads, seeds):
    import torch
    from syhydiff.policy import build_model, load_checkpoint

    version = subprocess.check_output([str(BINARY), "--version"], text=True).splitlines()[0]
    if "1.27.1" not in version:
        raise RuntimeError(f"Expected SUMO 1.27.1, got {version}")
    print(version, "| PyTorch", torch.__version__)
    for road in roads:
        seen = {}
        for seed in seeds:
            source, case, weights = inputs(road, seed)
            for name, sha in case["native_inputs"].items():
                path = source.parents[1] / name
                if path not in seen:
                    seen[path] = checksum(path)
                if seen[path] != sha:
                    raise ValueError(f"Input mismatch for {path}")
        build_model(load_checkpoint(weights, road))
        print(f"{road}: verified {len(seeds)} cases, {len(seen)} SUMO inputs and {weights.name}")


def episode(road, seed, dest):
    sys.path.insert(0, str(SUMO / "tools"))
    import torch

    torch.set_num_threads(1)
    from syhydiff.adaptive_clock import observe
    from syhydiff.adaptive_kinematic import install as motion
    from syhydiff.fixed_clearance_audit import label_result, observe_lamps
    from syhydiff.native_spawn_ls import direct_spawn
    from syhydiff.queue_cost import install_cloud
    from syhydiff.route_handoff import install_route_handoff
    from syhydiff.speed_handoff import install_speed_handoff

    from syhydiff import (
        native_joint,
        policy,
        radio_control,
        service_opportunity,
        substep_engine,
    )

    source, case, weights = inputs(road, seed)
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, dest / "case.json")
    with ExitStack() as stack:
        use = stack.enter_context
        radio = use(radio_control.install(dest))
        use(install_speed_handoff(dest))
        use(observe_lamps(dest))
        use(observe(dest))
        use(motion(dest))
        channel = use(install_route_handoff(dest))
        use(install_cloud(dest))
        use(substep_engine.install(dest))
        load_model, signal_service = use(policy.install(dest, weights))
        use(service_opportunity.install(dest / "opportunity.json", radio, channel, signal_service))
        use(direct_spawn())
        native_joint.run(case, dest, weights, load_model)
    label_result(dest)
    row = evaluate(dest)
    write(dest / "metrics.json", row)
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=(*NETWORKS, "all"), default="grid")
    parser.add_argument("--seed", choices=[str(n) for n in SEEDS] + ["all"], default="8791")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify SUMO, scenarios and weights without running SUMO traffic",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    roads = NETWORKS if args.network == "all" else [args.network]
    seeds = SEEDS if args.seed == "all" else [int(args.seed)]
    output = args.output.resolve()
    validate_sumo()
    if args.check:
        check_installation(roads, seeds)
        return
    if args.worker:
        episode(roads[0], seeds[0], output)
        return

    # Use one fresh interpreter and one SUMO process for each seed.
    env = dict(
        os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    rows = []
    for road in roads:
        for seed in seeds:
            dest = output / road / str(seed)
            if dest.exists():
                if not (dest / "metrics.json").is_file():
                    raise RuntimeError(f"Incomplete run in {dest}. Select a new --output directory.")
                source, case, weights = inputs(road, seed)
                result = json.loads((dest / "result.json").read_bytes())
                if checksum(source) != checksum(dest / "case.json") or result[
                    "checkpoint_sha256"
                ] != checksum(weights):
                    raise ValueError(f"Case or weights changed in {dest}. Select a new --output directory.")
                print(f"Reusing {dest}")
            else:
                print(f"Running {road}, seed {seed} ...", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--network",
                        road,
                        "--seed",
                        str(seed),
                        "--output",
                        str(dest),
                    ],
                    env=env,
                    check=True,
                )
            rows.append(evaluate(dest))
    summary = summarize(rows)
    write(output / f"summary_{args.network}_{args.seed}.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
