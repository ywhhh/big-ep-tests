#!/usr/bin/env python3
"""A single barrier-launched Kimi Decode client round, Python 3.10+ stdlib."""
import argparse
import asyncio
import csv
import gzip
import ipaddress
import json
import math
import os
import random
import statistics
import time
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlsplit

CLOCK = time.perf_counter_ns
LIMIT = 2 << 20


class Invalid(Exception):
    """Only local diagnostic codes, never server-provided content."""


def require(ok, code):
    if not ok:
        raise Invalid(code)


def endpoint(line):
    parsed = urlsplit(line)
    require(parsed.scheme == "http" and parsed.port and parsed.path in ("", "/")
            and not (parsed.query or parsed.fragment or "@" in parsed.netloc), "endpoint_format")
    return str(ipaddress.IPv4Address(parsed.hostname)), parsed.port


def packet(cfg, number, address):
    # Distinct deterministic prompts in Kimi's non-special vocabulary. All serialized
    # before opening any sockets. The same seed produces paired runs across QoS levels.
    rng = random.Random((cfg.seed << 20) + number)
    prompt = memoryview(rng.randbytes(2 * cfg.input_len)).cast("H").tolist()
    body = dict(model=cfg.model, prompt=prompt, add_special_tokens=False,
                max_tokens=cfg.output_len, temperature=0, ignore_eos=True, stream=True,
                stream_options=dict(include_usage=True, continuous_usage_stats=True))
    if cfg.kv_transfer_params is not None:
        body["kv_transfer_params"] = cfg.kv_transfer_params
    raw = json.dumps(body, separators=(",", ":")).encode()
    return (f"POST /v1/completions HTTP/1.1\r\nHost: {address[0]}:{address[1]}\r\n"
            f"Content-Type: application/json\r\nAccept: text/event-stream\r\n"
            f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n").encode() + raw


async def response_parts(reader):
    """No proxy or retry. Decode HTTP/1.1 framing independently of SSE framing."""
    header = await reader.readuntil(b"\r\n\r\n")
    lines = header.split(b"\r\n")
    status = int(lines[0].split()[1])
    require(status == 200, f"http_{status}")
    headers = {k.lower(): v.strip().lower() for line in lines[1:] if line
               for k, v in [line.split(b":", 1)]}
    require(headers.get(b"content-type", b"").split(b";")[0].strip() == b"text/event-stream",
            "not_event_stream")
    if headers.get(b"transfer-encoding") == b"chunked":
        while True:
            size = int((await reader.readuntil(b"\r\n")).split(b";")[0].strip(), 16)
            require(0 <= size <= LIMIT, "chunk_size")
            if not size:
                while (await reader.readuntil(b"\r\n")) != b"\r\n":
                    pass
                return
            yield await reader.readexactly(size)
            require(await reader.readexactly(2) == b"\r\n", "chunk_crlf")
    else:
        require(b"transfer-encoding" not in headers, "unsupported_encoding")
        left = int(headers[b"content-length"]) if b"content-length" in headers else None
        while left is None or left > 0:
            data = await reader.read(min(left, 65536) if left is not None else 65536)
            if not data:
                require(left is None, "truncated_http")
                return
            yield data
            if left is not None:
                left -= len(data)


async def events(reader):
    pending, data = b"", []
    async for part in response_parts(reader):
        # Events coalesced by TCP have the same observed arrival timestamp.
        now = CLOCK()
        lines = (pending + part).split(b"\n")
        pending = lines.pop()
        require(len(pending) <= LIMIT, "sse_line_size")
        for line in lines:
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                data.append(line[5:].lstrip(b" "))
            elif not line and data:
                yield now, b"\n".join(data)
                data = []
    require(not pending and not data, "truncated_sse")


async def receive(reader, cfg, sent):
    seq, total, finish, terminal, done = [], 0, False, False, False
    stream_id, metrics = None, {}
    async for t, data in events(reader):
        require(not done, "after_done")
        if data == b"[DONE]":
            done = True
            continue
        require(not terminal, "after_usage")
        obj = json.loads(data)
        require(isinstance(obj, dict) and not obj.get("error"), "sse_error")
        if stream_id is None:
            stream_id = obj.get("id")
        require(stream_id and stream_id == obj.get("id"), "stream_id")
        choices, use = obj.get("choices"), obj.get("usage")
        require(isinstance(use, dict), "continuous_usage_missing")
        n = use.get("completion_tokens")
        require(type(n) is int and total <= n <= cfg.output_len, "invalid_completion_count")
        require(use.get("prompt_tokens") == cfg.input_len and
                use.get("total_tokens") == cfg.input_len + n, "usage_lengths")
        if choices == []:
            require(finish and n == total == cfg.output_len, "final_usage_mismatch")
            terminal = True
            info = obj.get("metrics") or {}
            spec = info.get("speculative_decoding") or {}
            for prefix, source, fields in [
                ("server_", info, ("time_to_first_token_ms", "generation_time_ms",
                                   "queue_time_ms", "mean_itl_ms")),
                ("spec_", spec, ("num_spec_steps", "num_accepted_draft_tokens",
                                 "num_draft_tokens", "mean_acceptance_length"))]:
                for field in fields:
                    v = source.get(field)
                    if type(v) in (int, float) and math.isfinite(v):
                        metrics[prefix + field] = v
            continue
        require(not finish and isinstance(choices, list) and len(choices) == 1
                and choices[0].get("index") == 0, "bad_choice")
        choice = choices[0]
        if choice.get("token_ids") is not None:
            require(len(choice["token_ids"]) == n - total, "delta_mismatch")
        if n > total:
            seq.append((t, n - total))
            total = n
        reason = choice.get("finish_reason")
        if reason is not None:
            require(reason == "length" and total == cfg.output_len, "bad_finish")
            finish = True
    require(done and finish and terminal, "incomplete_stream")
    require(seq and seq[0][0] >= sent, "bad_timestamps")
    if total > 1:
        require(seq[-1][0] > seq[0][0], "unobservable_tpot")
    return seq, metrics


async def run(cfg, addresses):
    slots = [i % len(addresses) for i in range(cfg.concurrency)]
    bodies = [packet(cfg, i, addresses[r]) for i, r in enumerate(slots)]
    sockets, tasks = {}, []

    async def prepare(i):
        sockets[i] = await asyncio.open_connection(*addresses[slots[i]], limit=LIMIT)

    try:
        # Complete every TCP handshake before the first request. Do not retry a
        # dropped connection in this wave because that changes the batch shape.
        await asyncio.wait_for(asyncio.gather(*(prepare(i) for i in range(len(slots)))), 30)
        epoch, origin = time.time_ns(), CLOCK()
        sent = []
        for i, body in enumerate(bodies):
            reader, writer = sockets[i]
            sent.append(CLOCK())
            writer.write(body)
            tasks.append(asyncio.create_task(receive(reader, cfg, sent[-1])))
        issued = CLOCK()
        bodies.clear()
        replies = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), cfg.timeout)
        failures = Counter(str(r) if isinstance(r, Invalid) else type(r).__name__
                           for r in replies if isinstance(r, BaseException))
        if failures:
            raise Invalid("response_errors " + json.dumps(failures, sort_keys=True))
        rows, series = [], []
        for i, (seq, metrics) in enumerate(replies):
            first, last = seq[0][0], seq[-1][0]
            rows.append(dict(request=i, rank=slots[i], sent_ns=sent[i]-origin, first_ns=first-origin,
                             last_ns=last-origin, ttft_ms=(first-sent[i])/1e6,
                             tpot_ms=(last-first)/1e6/(cfg.output_len-1) if cfg.output_len>1 else None,
                             input_tokens=cfg.input_len, output_tokens=sum(x[1] for x in seq),
                             chunks=len(seq), first_chunk_tokens=seq[0][1], **metrics))
            series.append([(t-origin, delta) for t, delta in seq])
        return epoch, (issued-origin)/1e6, rows, series
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        for _, writer in sockets.values():
            writer.close()


def summarize(cfg, epoch, dispatch_ms, rows, series, ranks):
    # (start, end): exclude both boundary frames, including any coalesced tokens.
    start = max(r["first_ns"] for r in rows)
    end = min(r["last_ns"] for r in rows)
    tokens = sum(n for seq in series for t,n in seq if start < t < end)
    width = end-start
    rate = tokens*1e9/width if tokens and width>0 else None
    if cfg.output_len >= 32:
        require(rate is not None, "no_steady_overlap")
    ttft = [r["ttft_ms"] for r in rows]
    tpot = sorted(r["tpot_ms"] for r in rows if r["tpot_ms"] is not None)
    output = sum(r["output_tokens"] for r in rows)
    require(output == cfg.output_len*cfg.concurrency, "output_total")
    span = max(r["last_ns"] for r in rows)-min(r["sent_ns"] for r in rows)
    return dict(valid=True, launch_unix_ns=epoch,
                launch_cst=datetime.fromtimestamp(epoch/1e9, timezone(timedelta(hours=8))).isoformat(),
                rank_count=ranks, concurrency=cfg.concurrency, seed=cfg.seed, model=cfg.model,
                input_len=cfg.input_len, output_len=cfg.output_len, total_output_tokens=output,
                succeeded=len(rows), failed=0, dispatch_ms=dispatch_ms, batch_span_ms=span/1e6,
                mean_ttft_ms=statistics.mean(ttft),
                mean_tpot_ms=statistics.mean(tpot) if tpot else None,
                p50_tpot_ms=statistics.median(tpot) if tpot else None,
                p99_tpot_ms=tpot[math.ceil(.99*len(tpot))-1] if tpot else None,
                steady_start_ns=start, steady_end_ns=end, steady_seconds=max(0,width)/1e9,
                steady_tokens=tokens, steady_tokens_s=rate,
                steady_tokens_s_per_rank=rate/ranks if rate and cfg.concurrency>=ranks else None,
                whole_wave_tokens_s=output*1e9/span,
                first_chunk_multi_token_requests=sum(r["first_chunk_tokens"]>1 for r in rows),
                event_count=sum(map(len,series)), token_count_source="continuous_usage_stats")


def save(cfg, rows, series):
    with (cfg.out/"requests.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    with gzip.open(cfg.out/"events.csv.gz", "wt", compresslevel=1, newline="") as f:
        w = csv.writer(f)
        w.writerow(["request","rank","arrival_ns","delta_tokens"])
        for row, seq in zip(rows,series):
            w.writerows((row["request"], row["rank"], t, n) for t,n in seq)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoints", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--input-len", type=int, default=131072)
    ap.add_argument("--output-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--kv-transfer-params", type=json.loads, default=None)
    cfg = ap.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=False)
    try:
        require(0<cfg.concurrency<=1024 and 0<cfg.input_len<=1048576 and 0<cfg.output_len<=65536
                and cfg.seed>=0 and 0<cfg.timeout<86400, "parameter_range")
        require(cfg.kv_transfer_params is None or isinstance(cfg.kv_transfer_params,dict), "kv_parameters")
        addresses = [endpoint(s.strip()) for s in cfg.endpoints.read_text().splitlines() if s.strip()]
        require(addresses and len(addresses)==len(set(addresses)), "duplicate_or_missing_ranks")
        if cfg.concurrency >= len(addresses):
            require(cfg.concurrency%len(addresses)==0, "unbalanced_ranks")
        if cfg.concurrency in (256,512) and cfg.input_len==131072 and cfg.output_len==1024:
            require(len(addresses)==64, "expected_64_endpoints")
        epoch,dispatch,rows,series = asyncio.run(run(cfg,addresses))
        save(cfg,rows,series)
        result = summarize(cfg,epoch,dispatch,rows,series,len(addresses))
    except Exception as exc:
        result = dict(valid=False, error=str(exc) if isinstance(exc,Invalid) else type(exc).__name__)
    txt = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    path = cfg.out/"summary.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(txt+"\n")
    tmp.replace(path)
    print(txt, flush=True)
    return 0 if result["valid"] else 1


if __name__=="__main__":
    raise SystemExit(main())
