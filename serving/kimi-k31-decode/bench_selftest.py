"""Loopback-only protocol and timing checks. No NPU, CUDA or model runtime."""
import asyncio
import csv
import gzip
import json
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 64


async def main():
    mode, hits, faults = "ok", Counter(), []

    async def respond(rank, reader, writer):
        try:
            header = await reader.readuntil(b"\r\n\r\n")
            assert header.startswith(b"POST /v1/completions HTTP/1.1")
            n = int(header.split(b"Content-Length: ")[1].split(b"\r")[0])
            parsed = json.loads(await reader.readexactly(n))
            assert parsed["ignore_eos"] and parsed["stream_options"]["continuous_usage_stats"]
            assert parsed["model"] == "kimi-k3.1-pro"
            assert len(parsed["prompt"]) == 32 and parsed["max_tokens"] == 8
            assert all(0 <= x < 163584 for x in parsed["prompt"])
            hits[rank] += 1
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                         b"Transfer-Encoding: chunked\r\n\r\n")
            def chunk(data):
                writer.write(b"%x\r\n" % len(data)+data+b"\r\n")
            for i, value in enumerate([0, 1, 4, 6, 8, 8]):
                if i in [2, 3, 4]:
                    await asyncio.sleep(.08)
                choices = [dict(index=0, text="", finish_reason="length" if i==4 else None)] if i<5 else []
                actual = 2 if mode=="backwards" and i==3 else value
                data = dict(id="test", choices=choices,
                            usage=dict(prompt_tokens=32,completion_tokens=actual,total_tokens=32+actual))
                if mode=="missing" and i==3:
                    del data["usage"]
                if mode=="bad_length" and i==5:
                    data["usage"]["prompt_tokens"] = 33
                if i==5:
                    data["metrics"] = {"speculative_decoding":{"mean_acceptance_length":2.7}}
                b = b"data: "+json.dumps(data).encode()+b"\r\n\r\n"
                chunk(b[:8])
                chunk(b[8:])
            if mode!="no_done":
                chunk(b"data: [DONE]\n\n")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except ConnectionError as e:
            if mode == "ok":
                faults.append(type(e).__name__)
        except Exception as e:
            faults.append(type(e).__name__)
        finally:
            writer.close()

    servers = [await asyncio.start_server(lambda r,w,i=i: respond(i,r,w),"127.0.0.1",0) for i in range(N)]
    try:
        with tempfile.TemporaryDirectory(prefix="bench_mock_",dir=HERE) as tmp:
            p = Path(tmp)
            endpoints = p/"addresses.txt"
            endpoints.write_text("".join("http://127.0.0.1:%d\n" % s.sockets[0].getsockname()[1] for s in servers))
            for cases, mode, expect in [(256,"ok",None),(512,"ok",None),
                                        (1,"backwards","invalid_completion_count"),
                                        (1,"bad_length","usage_lengths"),
                                        (1,"missing","continuous_usage_missing"),
                                        (1,"no_done","incomplete_stream")]:
                hits.clear()
                out = p/(mode+str(cases))
                client = await asyncio.create_subprocess_exec(
                    sys.executable, "-B", str(HERE/"bench.py"), "--endpoints", str(endpoints),
                    "--out", str(out), "--concurrency", str(cases), "--input-len", "32",
                    "--output-len", "8", "--timeout", "10", stdout=asyncio.subprocess.PIPE)
                stdout, _ = await client.communicate()
                result = json.loads(stdout)
                assert not faults and result == json.loads((out/"summary.json").read_text()), faults
                if expect is not None:
                    assert not result["valid"] and client.returncode==1 and expect in result["error"], result
                    print("rejected", mode, expect)
                    continue
                assert client.returncode == 0 and result["valid"] and result["succeeded"]==cases, result
                assert len(hits)==N and all(value==cases//N for value in hits.values())
                with (out/"requests.csv").open() as f:
                    rows = list(csv.DictReader(f))
                with gzip.open(out/"events.csv.gz","rt") as f:
                    events = list(csv.DictReader(f))
                assert len(rows)==cases and len(events)==4*cases
                assert all(float(x["spec_mean_acceptance_length"])==2.7 for x in rows)
                assert all(int(x["delta_tokens"])==[1,3,2,2][i%4] for i,x in enumerate(events))
                mean = statistics.mean((int(x["last_ns"])-int(x["first_ns"]))/7e6 for x in rows)
                assert abs(mean-result["mean_tpot_ms"])<1e-8
                assert result["steady_tokens"]==5*cases and result["steady_tokens_s"]>0, result
                assert result["steady_tokens_s_per_rank"]==result["steady_tokens_s"]/N
                print("passed",cases,"ranks",N,"output",result["total_output_tokens"],
                      "window tokens",result["steady_tokens"])
    finally:
        for server in servers:
            server.close()
            await server.wait_closed()


if __name__=="__main__":
    asyncio.run(main())
