#!/usr/bin/env python3
"""Check saved EP64 measurements and aggregate r1..r4. No NPU or network access."""
import argparse
import csv
import gzip
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
TAG = re.compile(r"(free|limited)-c(256|512)-r([1-4])")
RANKS, INPUT, OUTPUT = 64, 131072, 1024


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def counters(path):
    result = {}
    for i, status, lines in json.loads(path.read_text())["probes"]:
        check(status == 200 and i not in result, f"{path}: endpoint {i}")
        c = Counter()
        for line in lines:
            label, value = line.rsplit(None, 1)
            key = label.partition("{")[0].removeprefix("vllm:")
            if key == "request_success_total":
                key = re.search(r'finished_reason="([^"]+)"', label)[1]
            if key == "prompt_tokens_by_source_total":
                key = re.search(r'source="([^"]+)"', label)[1]
            c[key] += int(float(value))
        needed = {"generation_tokens_total", "length", "external_kv_transfer", "local_compute",
                  "local_cache_hit", "num_preemptions_total", "num_requests_waiting",
                  "num_requests_running", "spec_decode_num_drafts_total",
                  "spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total"}
        check(needed <= c.keys(), f"{path}: missing {needed-c.keys()}")
        result[i] = c
    check(set(result) == set(range(RANKS)), f"{path}: missing ranks")
    return result


def server_metrics(base, tag, n):
    start, end = [counters(base / "metrics" / f"{tag}-{suffix}.json") for suffix in ("start", "end")]
    sums = Counter()
    bs = n // RANKS
    for i in range(RANKS):
        delta = end[i].copy()
        delta.subtract(start[i])
        check(delta["length"] == bs and delta["generation_tokens_total"] == bs*OUTPUT
              and delta["external_kv_transfer"] == bs*(INPUT-1)
              and delta["local_compute"] == bs and delta["local_cache_hit"] == 0
              and delta["num_preemptions_total"] == 0
              and end[i]["num_requests_running"] == end[i]["num_requests_waiting"] == 0
              and delta["spec_decode_num_draft_tokens_total"] == 3*delta["spec_decode_num_drafts_total"] > 0
              and 0 <= delta["spec_decode_num_accepted_tokens_total"] <= delta["spec_decode_num_draft_tokens_total"],
              f"{base}/{tag}: unexpected server counts on DP {i}")
        sums.update(delta)
    return 1 + sums["spec_decode_num_accepted_tokens_total"] / sums["spec_decode_num_drafts_total"]


def recount(base, path):
    tag = path.name
    mode, count, _ = TAG.fullmatch(tag).groups()
    n = int(count)
    s = json.loads((path / "summary.json").read_text())
    check(s["valid"] and not s["failed"] and s["rank_count"] == RANKS
          and s["concurrency"] == s["succeeded"] == n
          and s["input_len"] == INPUT and s["output_len"] == OUTPUT, str(path))
    requests = read_csv(path / "requests.csv")
    check(len(requests) == n, f"{path}: request count")
    lo = max(int(r["first_ns"]) for r in requests)
    hi = min(int(r["last_ns"]) for r in requests)
    first, last, tokens, frames = [None]*n, [0]*n, [0]*n, [0]*n
    window = 0
    with gzip.open(path / "events.csv.gz", "rt", newline="") as f:
        events = csv.reader(f)
        check(next(events) == ["request", "rank", "arrival_ns", "delta_tokens"], str(path))
        for row in events:
            i, rank, t, delta = map(int, row)
            check(0 <= i < n and rank == i % RANKS and t >= last[i] and delta > 0, str(path))
            if first[i] is None:
                check(delta == 1, f"{path}: first chunk contains multiple tokens")
                first[i] = t
            last[i] = t
            tokens[i] += delta
            frames[i] += 1
            if lo < t < hi:
                window += delta
    for i, r in enumerate(requests):
        check(int(r["request"]) == i and int(r["rank"]) == i % RANKS
              and int(r["input_tokens"]) == INPUT and int(r["output_tokens"]) == tokens[i] == OUTPUT
              and int(r["chunks"]) == frames[i] and first[i] == int(r["first_ns"])
              and last[i] == int(r["last_ns"]) and int(r["sent_ns"]) <= first[i] < last[i],
              f"{path}: request {i} does not match events")
    check(lo < hi and lo == s["steady_start_ns"] and hi == s["steady_end_ns"]
          and window == s["steady_tokens"] and sum(frames) == s["event_count"]
          and sum(tokens) == s["total_output_tokens"], f"{path}: window mismatch")
    values = sorted((b-a)/1e6/(OUTPUT-1) for a,b in zip(first,last))
    span = max(last)-min(int(r["sent_ns"]) for r in requests)
    metrics = dict(mean_tpot_ms=st.mean(values), p50_tpot_ms=st.median(values),
                   p99_tpot_ms=values[math.ceil(.99*n)-1], steady_tokens_s=window*1e9/(hi-lo),
                   steady_seconds=(hi-lo)/1e9, whole_wave_tokens_s=sum(tokens)*1e9/span)
    for k, v in metrics.items():
        check(math.isclose(v, s[k]), f"{path}: mismatched {k}")
    return dict(run=base.name, tag=tag, mode=mode, concurrency=n, seed=s["seed"], success=n,
                generated=sum(tokens), mean_ms=metrics["mean_tpot_ms"], p50_ms=metrics["p50_tpot_ms"],
                p99_ms=metrics["p99_tpot_ms"], steady=metrics["steady_tokens_s"],
                per_npu=metrics["steady_tokens_s"]/RANKS, wave=metrics["whole_wave_tokens_s"],
                window=metrics["steady_seconds"], preempts=0, accept=server_metrics(base, tag, n))


def historical():
    samples = {(s["run"], s["tag"]): s for s in read_csv(RESULTS / "timing_examples.csv")}
    for r in read_csv(RESULTS / "rounds.csv"):
        if not TAG.fullmatch(r["tag"]):
            continue
        item = {k: v if k in ("run", "tag", "mode") else float(v) for k, v in r.items()}
        check(item["finished"] == item["success"] and item["waiting"] == 0
              and item["external"] == INPUT-1 and item["local"] == 1 and item["localhit"] == 0
              and item["spec_tokens"] == 3 and item["peak_ranks"] == item["npu_samples"] == RANKS
              and item["business_min"] == item["business"], r["tag"])
        example = samples.pop((r["run"], r["tag"]))
        a = {k:float(v) for k, v in example.items() if k not in ("run", "tag")}
        check(a["input_tokens"] == INPUT and a["output_tokens"] == OUTPUT
              and a["first_chunk_tokens"] == 1 and a["wave_outputs"] == item["generated"]
              and a["seed"] == item["seed"] and a["concurrency"] == item["concurrency"]
              and a["accepted"] == sum(a[f"accepted_pos{i}"] for i in (1,2,3))
              and a["before_trim_minus_outputs"] == a["drafts"]+a["accepted"]-a["wave_outputs"],
              r["tag"])
        verify = [(a["tpot_ms"], (a["last_ns"]-a["first_ns"])/1e6/(OUTPUT-1)),
                  (a["ttft_ms"], (a["first_ns"]-a["sent_ns"])/1e6),
                  (item["steady"], a["steady_tokens"]*1e9/(a["steady_end_ns"]-a["steady_start_ns"])),
                  (item["wave"], a["wave_outputs"]/a["wave_seconds"]),
                  (item["accept"], 1+a["accepted"]/a["drafts"]),
                  (item["mean_ms"], a["round_tpot_mean_ms"])]
        check(all(math.isclose(x,y) for x,y in verify), f"{r['tag']}: timing example mismatch")
        yield item
    check(not samples, "orphaned timing examples")


def aggregate(records):
    groups = defaultdict(list)
    for r in records:
        mode, count, i = TAG.fullmatch(r["tag"]).groups()
        n = int(count)
        check(mode == r["mode"] and r["concurrency"] == r["success"] == n
              and r["seed"] == 1024 + 100*n + int(i) and r["generated"] == OUTPUT*n
              and r["preempts"] == 0 and abs(r["accept"]-2.7) < .06
              and r["window"] > 0 and math.isclose(r["per_npu"]*RANKS, r["steady"]), r["tag"])
        groups[r["run"], n, mode].append(r)

    outputs = {}
    for (run, n, mode), rows in sorted(groups.items()):
        check(len(rows) == 4 and len({r["tag"] for r in rows}) == 4,
              f"{run}/{mode}/c{n}: expected r1 through r4 exactly once")
        def values(k):
            return [r[k] for r in rows]
        output = dict(run=run, mode=mode, concurrency=n, dp_bs=n//RANKS,
                      rounds=4, requests=4*n, tokens=4*n*OUTPUT)
        for key in ("mean_ms", "p50_ms", "p99_ms", "steady", "per_npu", "wave", "accept", "window",
                    "hbm_med", "pool", "business", "weight", "simulated_hold"):
            if key in rows[0]:
                output[key] = st.mean(values(key))
        for key in ("mean_ms", "steady"):
            output[key+"_low"] = min(values(key))
            output[key+"_high"] = max(values(key))
        if "hbm_max" in rows[0]:
            output["hbm_top"] = max(values("hbm_max"))
        output["mean_ms_sd"] = st.stdev(values("mean_ms"))
        output["preempts"] = sum(values("preempts"))
        if "pool" in output:
            output["free_pool"] = output["pool"]-output["business"]
        outputs[run,n,mode] = output
        baseline = outputs.get((run, n, "free"))
        for key in ("mean_ms", "steady", "wave"):
            output["pct_"+key] = 100*(output[key]/baseline[key]-1) if baseline else None
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs="+", help="Directories with measure/ and metrics/")
    ap.add_argument("--out", type=Path, help="Create a new CSV file, otherwise print CSV to stdout")
    args = ap.parse_args()
    if args.runs:
        check(len({p.name for p in args.runs}) == len(args.runs), "Run directory names must be unique")
        records = []
        for base in args.runs:
            paths = sorted(p for p in (base/"measure").iterdir() if TAG.fullmatch(p.name))
            check(paths, f"{base}: no measurement rounds")
            records.extend(recount(base, p) for p in paths)
        outputs = aggregate(records)
    else:
        outputs = aggregate(historical())
        expected = read_csv(RESULTS / "results.csv")
        check(len(expected) == len(outputs) == 6, "expected six historical groups")
        for row in expected:
            out = outputs[row["run"], int(row["concurrency"]), row["mode"]]
            check(out.keys() == row.keys(), "historical columns changed")
            for k,v in out.items():
                check(v == row[k] if isinstance(v, str) else math.isclose(v, float(row[k])),
                      f"{row['run']}/{row['mode']}: mismatched {k}")
    def write(f):
        writer = csv.DictWriter(f, fieldnames=list(next(iter(outputs.values()))), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs.values())
    if args.out:
        with args.out.open("x", newline="", encoding="utf-8") as f:
            write(f)
    else:
        write(sys.stdout)


if __name__ == "__main__":
    main()
