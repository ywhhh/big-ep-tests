"""One coordinating client on the shared filesystem. The nodes run node.py."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time

from service.serve import parse_nodes

HERE = Path(__file__).resolve().parent
PYTHON = [sys.executable, "-B"]


def prepare(path, capacity, limit):
    nodes = ",".join(parse_nodes(os.environ["NODES"]))
    endpoints = sp.check_output(PYTHON + [str(HERE/"service/serve.py"), "--nodes", nodes, "--endpoints"])
    path.mkdir(parents=True)
    (path/"endpoints").write_bytes(endpoints)
    (path/"plan.json").write_text(json.dumps(dict(nodes=nodes, capacity=capacity, limit=limit), indent=2))
    print(path, f"capacity={capacity}, paired 2T={limit}", flush=True)


def schedule(cfg):
    yield ("smoke", 64, 64, 601)
    sizes = (256, 512) if cfg["capacity"] == 144 else (256,)
    for mode in (["free", "limited"] if cfg["limit"] else ["free"]):
        for n in sizes:
            for r in range(5):
                yield (f"{mode}-c{n}-r{r}", n, 1024, 1024 + n*100 + r)
    if cfg["limit"] and cfg["capacity"] == 144:
        for n in sizes:
            yield (f"restored-c{n}-r1", n, 1024, 1025 + n*100)


def sweep(path):
    cfg = json.loads((path/"plan.json").read_text())
    health = PYTHON + [str(HERE/"metrics.py"), str(path)]
    stop = path/"stop"
    def check():
        if stop.exists():
            raise RuntimeError("A node stopped. Check node*/engine.log and the node terminals.")
    def wait_for(marker, seconds=360):
        deadline = time.monotonic()+seconds
        while not all((path/f"node{i}"/marker).exists() for i in range(4)):
            if marker != "closed":
                check()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing {marker} confirmations, check each node.")
            time.sleep(2)
        if marker != "closed":
            check()
    def switch(order, ack):
        print(f"Waiting for all four nodes: {order}", flush=True)
        (path/order).touch()
        wait_for(ack)
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    (path/"client.started").touch(exist_ok=False)
    try:
        wait_for("started", 900)
        deadline = time.monotonic()+3600
        while sp.run(health, timeout=45).returncode:
            check()
            if time.monotonic() >= deadline:
                raise TimeoutError("Not all APIs became healthy in time")
            time.sleep(10)
        for tag, n, length, seed in schedule(cfg):
            check()
            if tag == "limited-c256-r0":
                switch("limit", "limited")
            if tag == "restored-c256-r1":
                switch("restore", "restored")
            print(f"Starting {tag}", flush=True)
            sp.run(health+[tag+"-start"], check=True, timeout=45)
            sp.run(PYTHON+[str(HERE/"bench.py"), "--endpoints", str(path/"endpoints"),
                "--out", str(path/"measure"/tag), "--concurrency", str(n), "--seed", str(seed),
                "--input-len", "131072", "--output-len", str(length), "--timeout", "480"],
                check=True, timeout=600)
            sp.run(health+[tag+"-end"], check=True, timeout=45)
            check()
            time.sleep(3)
        if cfg["limit"] and not (path/"restore").exists():
            switch("restore", "restored")
    finally:
        stop.touch()
    wait_for("closed", 300)
    sp.run(PYTHON+[str(HERE/"summarize.py"), "--runs", str(path), "--out", str(path/"results.csv")],
           check=True)
    sp.run(PYTHON+[str(HERE/"hbm.py"), str(path)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["init","run","stop","plan"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--capacity", type=int, choices=[144,72], default=144, help="init only")
    ap.add_argument("--baseline-only", action="store_true", help="init only, no QoS reads or writes")
    args = ap.parse_args()
    os.umask(0o077)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        ap.error("Invalid run ID")
    path = Path(os.environ["WORK"]).resolve(strict=True)/"runs"/args.run
    if args.action == "init":
        prepare(path,args.capacity,not args.baseline_only)
    elif args.action == "stop":
        (path/"stop").touch()
    elif args.action == "plan":
        for measurement in schedule(json.loads((path/"plan.json").read_text())):
            print(*measurement)
    else:
        if args.baseline_only or args.capacity != 144:
            ap.error("Use init to configure the run. Check the plan before starting.")
        sweep(path)


if __name__ == "__main__":
    main()
