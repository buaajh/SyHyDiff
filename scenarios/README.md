# SUMO scenarios

The three networks use the background traffic inputs from [CILight](https://github.com/buaajh/CILight/tree/main/scenarios). Each directory contains the SUMO configuration and its dependencies. The SyHyDiff runner adds emergency missions through TraCI. Opening a `.sumocfg` directly shows the underlying traffic.

| Network | SUMO configuration | CILight profile | SUMO start (s) | Missions per hour |
|---|---|---|---:|---:|
| Grid 4×4 | [grid4x4.sumocfg](grid/grid4x4.sumocfg) | grid16 | 0 | 4 |
| Ingolstadt | [ingolstadt21.sumocfg](ing/ingolstadt21.sumocfg) | ingolstadt21 | 57,600 | 6 |
| Nanshan | [osm.sumocfg](nanshan/osm.sumocfg) | nanshan55 | 0 | 6 |

Each `cases/<seed>.json` describes a 3,600 s evaluation for one seed from 8791 to 8800. Mission release times are relative to the start of the run. The `free_flow_s` map gives a reference travel time in seconds for each mission ID. The `native_inputs` map records SHA-256 checksums of the files that the runner copies for each run.

## Sources and terms

The original traffic data retain their own terms. See [CILight's data notes](https://github.com/buaajh/CILight/blob/main/DATASETS.md) for the source records.

- Grid and Ingolstadt come from the `grid4x4` and `ingolstadt21` scenarios in [RESCO](https://github.com/Pi-Star-Lab/RESCO). The GPL-3.0 texts accompany [Grid](grid/LICENSE) and [Ingolstadt](ing/LICENSE). On 2026-12-19 the SyHyDiff release replaced machine-specific paths in the NetEdit comments of both `.net.xml` files with their filenames. The network elements, route files, and demand remain unchanged.
- Nanshan's map data are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The source records do not specify a separate license for the complete Nanshan simulation scenario, including its demand files.
