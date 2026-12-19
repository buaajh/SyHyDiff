# SyHyDiff

SyHyDiff coordinates emergency vehicle routing, traffic signals and vehicle motion. It uses discrete diffusion for signal phases and continuous diffusion for vehicle acceleration. This repository contains the evaluation code, trained weights and SUMO scenarios for three road networks.

## Installation

Use Python 3.12 and [Eclipse SUMO 1.27.1](https://sumo.dlr.de/docs/Downloads.php). The runner loads TraCI from the same SUMO installation.

```bash
git clone https://github.com/buaajh/SyHyDiff.git
cd SyHyDiff
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS. Then install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Set `SUMO_HOME` to the directory containing `bin/` and `tools/`. Adjust the example path for your installation.

```powershell
$env:SUMO_HOME = 'C:\Program Files (x86)\Eclipse\Sumo'
```

```bash
export SUMO_HOME=/opt/sumo-1.27.1
```

## Run evaluation

| Network | Argument | Signals | Missions per hour | SUMO configuration | Weights |
|---|---|---:|---:|---|---|
| Grid 4×4 | `grid` | 16 | 4 | [grid4x4.sumocfg](scenarios/grid/grid4x4.sumocfg) | [grid.pt](weights/grid.pt) |
| Ingolstadt | `ing` | 21 | 6 | [ingolstadt21.sumocfg](scenarios/ing/ingolstadt21.sumocfg) | [ing.pt](weights/ing.pt) |
| Nanshan | `nanshan` | 55 | 6 | [osm.sumocfg](scenarios/nanshan/osm.sumocfg) | [nanshan.pt](weights/nanshan.pt) |

```bash
# Check SUMO, all scenario files and the three checkpoints
python run.py --check --network all --seed all

# Run one episode
python run.py --network grid --seed 8791

# Evaluate all three networks on seeds 8791–8800
python run.py --network all --seed all
```

The runner loads the matching inference checkpoint and adds emergency missions through TraCI. Each episode lasts 3,600 simulated seconds with a 0.1 s simulation step. Signals update every 5 s and vehicles update every 1 s. The one-way V2I delay is 0.1 s and the packet loss probability is 1%.

Runs execute sequentially. Each episode writes `runs/<network>/<seed>/metrics.json` and the underlying simulation logs. Completed episodes are reused. Pass `--output runs/new` to run again in a fresh directory.

The full evaluation writes `runs/summary_all_all.json`. It reports arrivals, completions and released missions, plus the mean and sample standard deviation across seeds for normalized completion time (NCT), first response time (RT), background travel time (ATT) and background waiting time (AWT). Times are in seconds except for the dimensionless NCT. Unfinished missions are censored at the end of the episode.

Each seed fixes the mission table and SUMO inputs. Closed-loop trajectories can still vary across runs, so use the ten-seed summaries for comparisons.

## Implementation

- [Cloud routing](syhydiff/cloud.py) and [queue delay estimates](syhydiff/queue_cost.py)
- [Diffusion models](syhydiff/models.py), [signal conditioning](syhydiff/ac_model.py) and [vehicle motion constraints](syhydiff/adaptive_kinematic.py)
- [Roadside coordination](syhydiff/route_handoff_latent.py), [V2I communication](syhydiff/radio_control.py) and [evaluation metrics](metrics.py)

## License

The original SyHyDiff code and trained weights are released under the [MIT License](LICENSE). The SUMO scenarios retain their respective terms. See [scenario sources and licenses](scenarios/README.md).
