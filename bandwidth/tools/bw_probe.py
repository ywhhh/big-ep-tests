#!/usr/bin/env python3
"""Memory-bandwidth probe for the Ascend bandwidth limiter.

Modes:
  read  - torch.sum(a)            (read-only HBM traffic)
  add   - torch.add(a,b,out=c)    (2 reads + 1 write)
  copy  - dst.copy_(src)          (1 read + 1 write; may use SDMA)
  fill  - a.fill_(1.0)            (write-only)

The reported GB/s counts the bytes moved by the kernel (decimal GB/s).
Run it on an otherwise idle card; use the same mode before/after applying
a limit to compare.

Examples:
  ASCEND_RT_VISIBLE_DEVICES=0 python3.11 tools/bw_probe.py --mode read --seconds 3
  python3.11 tools/bw_probe.py --mode add --device 0 --mb 256 --json
"""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["read", "add", "copy", "fill"], default="read")
    ap.add_argument("--device", type=int, default=0,
                    help="physical card id; ignored if ASCEND_RT_VISIBLE_DEVICES is already set")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--mb", type=int, default=256, help="buffer size in MiB per tensor")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device)

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    mb = max(16, args.mb)

    def make_fp16():
        n = mb * 1024 * 1024 // 2
        return torch.randn(n, dtype=torch.float16, device=dev)

    def make_u8():
        n = mb * 1024 * 1024
        return torch.empty(n, dtype=torch.uint8, device=dev)

    if args.mode == "read":
        a = make_fp16()
        def step():
            return torch.sum(a)
        bytes_per = mb * 1024 * 1024
    elif args.mode == "add":
        a, b, c = make_fp16(), make_fp16(), make_fp16()
        def step():
            torch.add(a, b, out=c)
        bytes_per = 3 * mb * 1024 * 1024
    elif args.mode == "copy":
        src, dst = make_u8(), make_u8()
        def step():
            dst.copy_(src)
        bytes_per = 2 * mb * 1024 * 1024
    else:  # fill
        a = make_fp16()
        def step():
            a.fill_(1.0)
        bytes_per = mb * 1024 * 1024

    for _ in range(3):
        step()
    torch.npu.synchronize()

    t0 = time.perf_counter()
    iters = 0
    while time.perf_counter() - t0 < args.seconds:
        step()
        iters += 1
    torch.npu.synchronize()
    dt = time.perf_counter() - t0
    gbps = bytes_per * iters / dt / 1e9

    result = {
        "mode": args.mode,
        "device": args.device,
        "mb": mb,
        "iters": iters,
        "seconds": round(dt, 3),
        "gbps": round(gbps, 1),
    }
    if args.label:
        result["label"] = args.label
    if args.json:
        print(json.dumps(result))
    else:
        print(f"{args.mode:4s} mb={mb:4d} iters={iters:6d} dt={dt:.3f}s  "
              f"{gbps:8.1f} GB/s ({gbps/1000:.3f} TB/s)")


if __name__ == "__main__":
    main()
