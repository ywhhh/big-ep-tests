"""One 16-card Ascend 950DT host, 256 MiB FP16 torch.sum read probe, no QoS writes."""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time

OUT = Path('/out')
CARDS = tuple(range(16))
BYTES = 256 * 1024 * 1024


def save(path, value):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def read_probe(device, seconds, path):
    # As in bwlimit_tool/bandwidth/tools/bw_probe.py, isolate the physical
    # card before torch_npu import. Its local index in this process is zero.
    os.environ['ASCEND_RT_VISIBLE_DEVICES'] = str(device)
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    a = torch.randn(BYTES // 2, dtype=torch.float16, device=torch.device('npu:0'))
    for _ in range(3):
        torch.sum(a)
    torch.npu.synchronize()
    steps = 0
    begin = time.perf_counter()
    while time.perf_counter() - begin < seconds:
        torch.sum(a)
        steps += 1
    torch.npu.synchronize()
    elapsed = time.perf_counter() - begin
    save(path, dict(device=device, mode='read', mb=256, iters=steps,
                    seconds=elapsed, gbps=BYTES * steps / elapsed / 1e9))


def idle(log):
    p = subprocess.run(['/usr/local/sbin/npu-smi', 'info'], capture_output=True,
                       text=True, timeout=30)
    log.write_text(p.stdout + p.stderr)
    if (p.returncode or p.stdout.count('No running processes') != 16 or
            len(re.findall(r'950DT\s*\|\s*OK\b', p.stdout)) != 16):
        raise RuntimeError(f'Cannot establish that all 16 cards are healthy and idle. See {log}')


def batch(devices, args, folder):
    children = {}
    try:
        for dev in devices:
            with (folder/f'dev{dev}.log').open('w') as log:
                cmd = [sys.executable, '-B', __file__, '--device', str(dev),
                       '--seconds', str(args.seconds), '--label', args.label]
                children[dev] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + args.seconds + 180
        for dev, child in children.items():
            rc = child.wait(timeout=max(1, deadline - time.monotonic()))
            if rc:
                raise RuntimeError(f'device {dev} exited {rc}, see {folder}/dev{dev}.log')
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        for child in children.values():
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    values = []
    for dev in devices:
        row = json.loads((folder/f'dev{dev}.json').read_text())
        if row['device'] != dev or row['seconds'] < args.seconds or not row['gbps'] > 0:
            raise RuntimeError(f'Bad measurement for device {dev}')
        print(f'{socket.gethostname()} {args.label} dev {dev}: {row["gbps"]:.1f} GB/s', flush=True)
        values.append(row)
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', default='probe')
    ap.add_argument('--batch', choices=[4, 8], default=8, type=int)
    ap.add_argument('--seconds', default=1.5, type=float)
    ap.add_argument('--idle-checked', action='store_true',
                    help='Host orchestrator has checked idle state outside the container')
    ap.add_argument('--device', type=int, choices=CARDS, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.label) or not math.isfinite(args.seconds) or args.seconds < 1:
        ap.error('Use a simple label and at least one second.')
    folder = OUT / ('qos-probe-' + args.label)
    summary = folder.with_suffix('.json')
    if args.device is not None:
        read_probe(args.device, args.seconds, folder/f'dev{args.device}.json')
        return
    if os.getenv('ASCEND_RT_VISIBLE_DEVICES', '') != ','.join(map(str, CARDS)):
        ap.error('Expose physical devices 0 through 15 in order')
    folder.mkdir(exist_ok=True)
    summary.unlink(missing_ok=True)
    start = dt.datetime.now().astimezone().isoformat()
    rows = []
    for first in range(0, len(CARDS), args.batch):
        if not args.idle_checked:
            idle(folder/f'idle-{first}.log')
        rows.extend(batch(CARDS[first:first+args.batch], args, folder))
    rates = [r['gbps'] for r in rows]
    result = dict(host=socket.gethostname(), label=args.label, mode='read', mb=256,
                  batch=args.batch, requested_seconds=args.seconds, start=start,
                  end=dt.datetime.now().astimezone().isoformat(), count=len(rows),
                  devices=rows, min_gbps=min(rates), median_gbps=statistics.median(rates),
                  mean_gbps=statistics.mean(rates), max_gbps=max(rates))
    save(summary, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
