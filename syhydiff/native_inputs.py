"""Load the published SUMO scenario unchanged and overlay only the emergency tasks."""

import os
import shutil
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMO = Path(os.environ.get("SUMO_HOME", "")).resolve()
BINARY = SUMO / "bin" / ("sumo.exe" if os.name == "nt" else "sumo")


def validate_sumo():
    if not BINARY.is_file() or not (SUMO / "tools" / "traci").is_dir():
        raise RuntimeError("Set SUMO_HOME to SUMO 1.27.1 (with bin/ and tools/).")


VEHICLE_TYPES = (
    '<routes><vType id="emvType" vClass="emergency" carFollowModel="Krauss" '
    'accel="1.9" decel="3.4" maxSpeed="12" sigma="0" speedFactor="1"/>'
    '<vType id="bgType" vClass="passenger" speedFactor="1"/></routes>'
)
MISSION_FIELDS = (
    "id",
    "release",
    "grade",
    "roundtrip",
    "home",
    "home_lane",
    "home_pos",
    "scene",
    "scene_lane",
    "scene_pos",
)


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare_command(case, output_dir):
    output_dir = Path(output_dir).resolve()
    stage = output_dir / "scenario"
    stage.mkdir(parents=True, exist_ok=True)
    source = ROOT / "scenarios" / case["network"]
    for name, expected in case["native_inputs"].items():
        if checksum(source / name) != expected:
            raise ValueError(f"Published scenario input changed: {name}")
        shutil.copyfile(source / name, stage / name)
    base = stage / case["sumocfg"]
    xml = ET.parse(base).getroot()
    extra = xml.find("input/additional-files")
    names = [i.strip() for i in extra.get("value").split(",")] if extra is not None else []
    emergency_file = stage / "emergency_type.add.xml"
    additions = ET.Element("additional")
    additions.append(ET.fromstring(VEHICLE_TYPES).find("vType[@id='emvType']"))
    ET.ElementTree(additions).write(emergency_file, encoding="utf-8", xml_declaration=True)
    names.append(emergency_file.name)
    return [
        str(BINARY),
        "-c",
        str(base),
        "--additional-files",
        ",".join(str(stage / i) for i in names),
        "--seed",
        str(case["seed"]),
        "--step-length",
        "1",
        "--time-to-teleport",
        "300",
        "--no-step-log",
        "true",
        "--no-warnings",
        "true",
        "--fcd-output",
        os.devnull,
        "--tripinfo-output",
        str(output_dir / "tripinfo.xml"),
        "--tripinfo-output.write-unfinished",
        "true",
        "--duration-log.statistics",
        "true",
        "--statistic-output",
        str(output_dir / "statistics.xml"),
    ]
