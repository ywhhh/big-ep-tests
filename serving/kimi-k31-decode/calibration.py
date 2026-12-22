"""Verify four completed calibration runs and write the raw per-device rates."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read(path):
    data = json.loads(path.read_text())
    speeds = {r["device"]:r["gbps"] for r in data["devices"]}
    if set(speeds)!=set(range(16)) or len(data["devices"])!=16 or min(speeds.values())<=0:
        raise ValueError(f"Expected 16 device results in {path}")
    return speeds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    root = ap.parse_args().path
    rows = []
    hosts = set()
    for i in range(4):
        node = root/f"node{i}"
        q = node/"qos"
        hosts.add((q/"checked").read_text().strip())
        if not (node/"closed").exists() or list((q/"state").glob("dev*.state")):
            raise RuntimeError(f"Check shutdown and restore on node {i}")
        if (q/"before").read_bytes()!=(q/"after").read_bytes():
            raise RuntimeError(f"Restore mismatch on node {i}")
        if (q/"current").read_text().count("target=9 bw_high=2000 GB/s bw_low=0 hardlimit=1")!=16:
            raise RuntimeError(f"Incomplete 2T readback on node {i}")
        a,b = (read(node/f"qos-probe-{mode}.json") for mode in ["base","limited"])
        rows.extend((node.name,dev,a[dev],b[dev]) for dev in range(16))
    if len(hosts)!=4:
        raise ValueError("Need four different nodes")
    with (root/"calibration.csv").open("w", newline="") as f:
        w=csv.writer(f)
        w.writerow(["host","device","base_gbs","limited_gbs"])
        w.writerows(rows)
    for i,mode in [(2,"base"),(3,"limited")]:
        values=[r[i] for r in rows]
        print(f"{mode} GB/s, min/median/max: {min(values):.1f}/{median(values):.1f}/{max(values):.1f}")
    if any(r[3]>=r[2] for r in rows):
        raise RuntimeError("Check devices without measured read slowdown")


if __name__ == "__main__":
    main()
