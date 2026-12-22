"""Summarize all 64 devices from per-rank allocator logs and host npu-smi samples."""
import argparse
import csv
import json
from pathlib import Path
import statistics

GIB = 1 << 30


def read_lines(f):
    with f.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def measures(base, cap):
    for node in range(4):
        d = base/f"node{node}"
        with (d/"hbm.csv").open() as f:
            series = list(csv.reader(f))
        if not series or any(len(row)!=17 for row in series):
            raise ValueError(f"Missing HBM samples on node {node}")
        if (d/"qos/checked").exists():
            q = d/"qos"
            if (q/"before").read_bytes() != (q/"after").read_bytes() or list((q/"state").glob("*.state")):
                raise ValueError(f"QoS not fully restored on node {node}")
        for local in range(16):
            rank = node*16 + local
            m = {r["stage"]: r for r in read_lines(d/f"memory-{rank}.jsonl")}
            j = m["initialize_from_config_exit"]
            if j["rank"] != rank or "compile_or_warm_up_model_exit" not in m:
                raise ValueError(f"Incomplete worker profile for rank {rank}")
            hold = d/f"hold-{rank}.json"
            reserved = 0
            if hold.exists():
                h = json.loads(hold.read_text())
                reserved = h["capacity_hold_bytes"]
                if h["observed_alloc_delta"]!=reserved or h["observed_free_delta"] < reserved-GIB//8:
                    raise ValueError(f"Reservation failed for rank {rank}")
            if reserved != (144-cap)*GIB:
                raise ValueError(f"Wrong reservation on rank {rank}")
            hw = max(int(row[local+1]) for row in series)/1024
            row = dict(rank=rank, idle_gib=int(series[0][local+1])/1024,
                       hold_gib=reserved/GIB, max_hw_gib=hw, net_peak_gib=hw-reserved/GIB,
                       weights_gib=(m["load_model_exit"]["allocated"]-m["load_model_enter"]["allocated"])/GIB,
                       kv_pool_gib=j["kv_allocated"]/GIB, pool_pages=j["num_blocks"],
                       page_mib=j["kv_block_bytes"]/(1<<20))
            peaks = read_lines(d/f"kv-peak-{rank}.jsonl")
            for bs in ([4,8] if cap==144 else [4]):
                pages = max(sum(g["unique"] for g in e["groups"] if not g["host_pool"])
                            for e in peaks if e["running"]==bs)
                row[f"active_pages_bs{bs}"] = pages
                row[f"active_gib_bs{bs}"] = pages*j["kv_block_bytes"]/GIB
            yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    base = ap.parse_args().run
    cap = json.loads((base/"plan.json").read_text())["capacity"]
    rows = list(measures(base,cap))
    with (base/"hbm_by_rank.csv").open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    vals = [r["net_peak_gib"] for r in rows]
    print(f"64 ranks: median peak {statistics.median(vals):.2f} GiB, max {max(vals):.2f} GiB, "
          f"min headroom {cap-max(vals):.2f} GiB")
