"""Checks that watch_temp.py reads CPU sensors and ignores the rest."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from watch_temp import read_temps  # noqa: E402


def sensor(root, hwmon, name, readings):
    d = root / "class" / "hwmon" / hwmon
    d.mkdir(parents=True)
    (d / "name").write_text(name + "\n")
    for i, (label, millideg) in enumerate(readings, 1):
        (d / f"temp{i}_input").write_text(f"{millideg}\n")
        (d / f"temp{i}_label").write_text(label + "\n")


def test_reads_cpu_and_skips_other_sensors(tmp_path):
    sensor(tmp_path, "hwmon0", "coretemp", [("Package id 0", 61000), ("Core 0", 58500)])
    sensor(tmp_path, "hwmon1", "nvme", [("Composite", 90000)])
    temps = read_temps(str(tmp_path))
    assert temps == {"coretemp/Package id 0": 61.0, "coretemp/Core 0": 58.5}


def test_falls_back_to_thermal_zones(tmp_path):
    for i, (kind, m) in enumerate([("acpitz", 50000), ("x86_pkg_temp", 72000)]):
        z = tmp_path / "class" / "thermal" / f"thermal_zone{i}"
        z.mkdir(parents=True)
        (z / "type").write_text(kind + "\n")
        (z / "temp").write_text(f"{m}\n")
    assert read_temps(str(tmp_path)) == {"x86_pkg_temp/thermal_zone1": 72.0}


def test_nothing_readable(tmp_path):
    assert read_temps(str(tmp_path)) == {}
