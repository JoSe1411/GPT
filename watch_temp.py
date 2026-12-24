#!/usr/bin/env python3
"""Watch CPU temperature during training and stop the run if it gets too hot.

Reads the kernel's sensor files (/sys/class/hwmon, else /sys/class/thermal),
so it needs no sudo and no lm-sensors. Every --interval seconds it logs the
hottest CPU reading to out/temps.csv. At --warn it prints a warning. At
--limit it writes out/STOPPED_FOR_HEAT.txt and sends SIGTERM to the training
process, which saves out/stopped.pt and exits.

  python watch_temp.py --check     # print the readings once; exit 1 if none can be read
  python watch_temp.py             # watch the run whose pid is in out/train.pid
"""
import argparse
import glob
import os
import signal
import sys
import time
from datetime import datetime

CPU_HWMON = ("coretemp", "k10temp", "zenpower", "cpu_thermal")  # Intel, AMD, Raspberry Pi
CPU_ZONES = ("x86_pkg_temp", "cpu", "soc")


def _read(path):
    with open(path) as f:
        return f.read().strip()


def read_temps(sys_root="/sys"):
    """Return {label: degrees C} for CPU sensors, or for every sensor if none is CPU-named."""
    cpu, other = {}, {}
    for d in sorted(glob.glob(os.path.join(sys_root, "class/hwmon/hwmon*"))):
        try:
            name = _read(os.path.join(d, "name"))
        except OSError:
            continue
        for f in sorted(glob.glob(os.path.join(d, "temp*_input"))):
            try:
                c = int(_read(f)) / 1000
            except (OSError, ValueError):
                continue
            lab_file = f.replace("_input", "_label")
            label = _read(lab_file) if os.path.exists(lab_file) else os.path.basename(f)[:-6]
            (cpu if name in CPU_HWMON else other)[f"{name}/{label}"] = c
    if cpu:
        return cpu
    zones = {}
    for z in sorted(glob.glob(os.path.join(sys_root, "class/thermal/thermal_zone*"))):
        try:
            kind, c = _read(os.path.join(z, "type")), int(_read(os.path.join(z, "temp"))) / 1000
        except (OSError, ValueError):
            continue
        zones[f"{kind}/{os.path.basename(z)}"] = c
    cpu_zones = {k: v for k, v in zones.items() if k.split("/")[0].startswith(CPU_ZONES)}
    return cpu_zones or other or zones


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=float, default=85.0, help="stop training at this many degrees C")
    ap.add_argument("--warn", type=float, default=80.0, help="print a warning at this many degrees C")
    ap.add_argument("--interval", type=float, default=30.0, help="seconds between readings")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--pid", type=int, default=None, help="default: read out/train.pid")
    ap.add_argument("--check", action="store_true", help="print readings once and exit")
    ap.add_argument("--sys_root", default="/sys", help="for tests only")
    a = ap.parse_args()

    temps = read_temps(a.sys_root)
    if a.check:
        if not temps:
            print("no temperature readings found")
            sys.exit(1)
        for k, v in temps.items():
            print(f"{k}: {v:.1f} C")
        print(f"hottest: {max(temps.values()):.1f} C")
        return
    if not temps:
        sys.exit("no temperature readings found; not starting the watch")

    pid_file = os.path.join(a.out_dir, "train.pid")
    pid = a.pid
    for _ in range(120):  # wait up to 2 minutes for train.py to write its pid
        if pid is None and os.path.exists(pid_file):
            pid = int(_read(pid_file))
        if pid is not None:
            break
        time.sleep(1)
    if pid is None:
        sys.exit(f"no training process: {pid_file} never appeared")

    os.makedirs(a.out_dir, exist_ok=True)
    log_path = os.path.join(a.out_dir, "temps.csv")
    new = not os.path.exists(log_path)
    peak, peak_at = 0.0, ""
    with open(log_path, "a") as log:
        if new:
            log.write("time,hottest_c,sensor\n")
        print(f"watching pid {pid}: warn at {a.warn:.0f} C, stop at {a.limit:.0f} C, every {a.interval:.0f} s")
        while alive(pid):
            temps = read_temps(a.sys_root)
            if temps:
                sensor, hottest = max(temps.items(), key=lambda kv: kv[1])
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log.write(f"{now},{hottest:.1f},{sensor}\n")
                log.flush()
                if hottest > peak:
                    peak, peak_at = hottest, now
                if hottest >= a.limit:
                    msg = f"{now}: {sensor} reached {hottest:.1f} C (limit {a.limit:.0f} C); sent SIGTERM to pid {pid}"
                    with open(os.path.join(a.out_dir, "STOPPED_FOR_HEAT.txt"), "w") as f:
                        f.write(msg + "\n")
                    print(msg, flush=True)
                    os.kill(pid, signal.SIGTERM)
                    for _ in range(120):  # give it up to 2 minutes to save and exit
                        if not alive(pid):
                            break
                        time.sleep(1)
                    else:
                        os.kill(pid, signal.SIGKILL)
                        print("training didn't exit after 2 minutes; killed it", flush=True)
                    break
                if hottest >= a.warn:
                    print(f"{now}: warning, {sensor} at {hottest:.1f} C", flush=True)
            time.sleep(a.interval)

    summary = f"peak {peak:.1f} C at {peak_at}"
    with open(os.path.join(a.out_dir, "temps_summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(f"training process ended; {summary}")


if __name__ == "__main__":
    main()
