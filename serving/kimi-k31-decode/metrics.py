"""Look up state and counters on this benchmark's 64 DP APIs."""
import sys,concurrent.futures,http.client,time,json,re
from pathlib import Path
from urllib.parse import urlsplit
base=Path(sys.argv[1])
addrs=[urlsplit(u) for u in (base/'endpoints').read_text().splitlines()]
if len(addrs)!=64 or len(set(addrs))!=64: raise ValueError("Need 64 distinct endpoints")
patterns=re.compile(r'^vllm:(?:num_requests_running|num_requests_waiting|num_preemptions_total|kv_cache_usage_perc|generation_tokens_total|prompt_tokens_total|prompt_tokens_by_source_total|request_success_total|spec_decode_num_draft_tokens_total|spec_decode_num_drafts_total|spec_decode_num_accepted_tokens_total|spec_decode_num_accepted_tokens_per_pos_total|num_requests_swapped|num_corrupted_reqs_total|iteration_tokens_total_count|request_prefill_kv_computed_tokens_sum)(?:\{[^\n]*\})?\s+[-+\d.Ee]+')
def fetch(tup):
 i,a=tup
 try:
  c=http.client.HTTPConnection(a.hostname,a.port,timeout=6)
  c.request('GET','/metrics' if len(sys.argv)>2 else '/health')
  r=c.getresponse(); body=r.read().decode();c.close()
  return (i,r.status,[l for l in body.splitlines() if patterns.match(l)])
 except Exception as exc:return (i,repr(exc),[])
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:probes=list(pool.map(fetch,enumerate(addrs)))
codes=[i for i,s,_ in probes if s==200]
if len(sys.argv)>2:
 root=base/'metrics'
 root.mkdir(parents=True,exist_ok=True)
 (root/(sys.argv[2]+'.json')).write_text(json.dumps({'time':time.time(),'probes':probes},indent=2))
print(time.strftime('%T'),len(codes),'healthy.',(str([(i,s) for i,s,_ in probes if s!=200][:3]) if len(codes)!=64 else 'All DP ranks ready.'))
if len(codes)<64:sys.exit(1)
