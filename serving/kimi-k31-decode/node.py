"""Run in the foreground on each of the four dedicated hosts. No remote shell."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import time

from qos import control
from service.serve import parse_nodes

HERE = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sample(folder, idle=False, hot=False):
    smi = sp.check_output(["npu-smi", "info"], text=True, timeout=30)
    check(len(re.findall(r"950DT\s*\|\s*OK\b", smi)) == 16, "Need 16 healthy 950DTs")
    usage = re.findall(r"(\d+)\s*/\s*147456\s*\|", smi)
    check(len(usage) == 16, "Expected 16 HBM-Usage entries of 144 GiB")
    if idle:
        check(smi.count("No running processes") == 16, "Expected idle devices")
    else:
        # Require host PID visibility. Verify workers belong to this exact bind mount.
        pids = re.findall(r"^\|\s*\d+\s*\|\s*(\d+)\s*\|", smi, re.M)
        workers = set()
        if hot:
            for f in folder.glob("memory-*.jsonl"):
                with f.open() as log:
                    row = json.loads(log.readline())
                workers.add(str(row["pid"]))
            check(len(workers) == 16, "Need all 16 worker logs before a hot QoS change")
        for pid in set(pids) | workers:
            proc = Path("/proc", pid)
            try:
                check((proc/"root/out").samefile(folder), f"Foreign process on NPU: {pid}")
            except FileNotFoundError:
                check(pid not in workers and not proc.exists(), f"Cannot verify PID {pid}")
    with (folder/"hbm.csv").open("a") as log:
        print(time.time(), *usage, sep=",", file=log)


def stop_engine(proc):
    if proc is None or proc.poll() is not None:
        return
    # The child has its own process group. Do not signal other services.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except sp.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    except ProcessLookupError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("serve", "calibrate", "restore"))
    ap.add_argument("--rank", required=True, type=int, choices=range(4))
    ap.add_argument("--run", required=True)
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()
    os.umask(0o077)
    work = Path(os.environ["WORK"]).resolve(strict=True)
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run), "Invalid run ID")
    root = work/"runs"/args.run
    folder = root/f"node{args.rank}"
    lock = (work/(".node-"+socket.gethostname()+".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.action == "restore":
        check((folder/"qos/checked").is_file(), "No matching QoS check for this run and node")
        control(folder, "restore")
        return
    check(work.is_absolute() and os.path.isabs(os.environ["WORK"]), "Use an absolute WORK path")
    cmd = ["bash", str(HERE/"container.sh"), str(folder), "python3", "-B"]
    root.mkdir(parents=True, exist_ok=True)
    folder.mkdir()
    check(not (root/"stop").exists(), "Use a new run ID")
    deadline = time.monotonic() + args.timeout
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    proc = None
    try:
        sample(folder, idle=True)
        if args.action == "calibrate":
            control(folder, "check")
            for mode in ["base", "limited"]:
                if mode == "limited":
                    control(folder, "set")
                sample(folder, idle=True)
                sp.run(cmd + ["/bench/probe.py", "--label", mode, "--idle-checked"],
                       check=True, timeout=600)
            return
        cfg = json.loads((root/"plan.json").read_text())
        ip = parse_nodes(cfg["nodes"])[args.rank]
        iface = os.environ["IFACE"]
        addr = sp.check_output(["ip", "-4", "-o", "addr", "show", "dev", iface], text=True)
        check(f" {ip}/" in addr, "Wrong node rank or network interface")
        if cfg["limit"]:
            control(folder, "check")
        (folder/"idle").touch()
        while not all((root/f"node{i}/idle").exists() for i in range(4)):
            check(time.monotonic()<deadline and not (root/"stop").exists(), "Startup cancelled")
            time.sleep(2)
        sample(folder, idle=True)
        with (folder/"engine.log").open("x") as log:
            proc = sp.Popen(cmd + ["/bench/service/serve.py", "--nodes", cfg["nodes"],
                "--node-rank", str(args.rank), "--iface", iface, "--capacity", str(cfg["capacity"])],
                start_new_session=True, stdout=log, stderr=sp.STDOUT)
        (folder/"started").touch()
        while not (root/"stop").exists():
            check(time.monotonic()<deadline, "Node timeout")
            check(proc.poll() is None, f"Engine stopped. Inspect {folder}/engine.log")
            sample(folder)
            if cfg["limit"]:
                if (root/"restore").exists() and not (folder/"restored").exists():
                    control(folder, "restore")
                    (folder/"restored").touch()
                elif (root/"limit").exists() and not (root/"restore").exists() and not (folder/"limited").exists():
                    sample(folder, hot=True)
                    control(folder, "set", hot=True)
                    sample(folder, hot=True)
                    (folder/"limited").touch()
            time.sleep(4)
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        if args.action == "serve":
            (root/"stop").touch()
        try:
            if (folder/"qos/checked").exists():
                control(folder, "restore")
        finally:
            stop_engine(proc)
        for retry in range(12):
            try:
                sample(folder, idle=True)
                break
            except RuntimeError:
                if retry == 11:
                    raise
                time.sleep(3)
        (folder/"closed").touch()


if __name__ == "__main__":
    main()
