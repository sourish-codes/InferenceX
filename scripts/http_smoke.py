import asyncio,json,time,statistics,platform
from pathlib import Path
import httpx,numpy as np
from inferencex.artifacts import ROOT
async def main():
    token=json.loads((ROOT/".inferencex"/"tokens.json").read_text())["infer"]
    h={"Authorization":"Bearer "+token};base="http://127.0.0.1:8008"
    async with httpx.AsyncClient(base_url=base,headers=h,timeout=15,limits=httpx.Limits(max_connections=10)) as c:
        s=(await c.get("/v1/sample?index=0")).json();payload={"version":"torch-fp32","pixels":s["pixels"],"timeout_ms":5000}
        for _ in range(5):await c.post("/v1/models/digit-cnn/infer",json=payload)
        rows=[]
        async def client():
            for _ in range(20):
                start=time.perf_counter();r=await c.post("/v1/models/digit-cnn/infer",json=payload);elapsed=(time.perf_counter()-start)*1000
                d=r.json();rows.append({"status":r.status_code,"http_ms":elapsed,"prediction":d.get("output",{}).get("class"),"queue_ms":d.get("queue_ms"),"execution_ms":d.get("execution_ms"),"batch_size":d.get("batch_size")})
        start=time.perf_counter();await asyncio.gather(*(client() for _ in range(10)));wall=time.perf_counter()-start
        ok=[x for x in rows if x["status"]==200];lat=[x["http_ms"] for x in ok]
        result={"scope":"Real localhost HTTP request/response round trip with JSON serialization, auth, scheduler and native runtime, 10 simultaneous clients x20 requests, same held-out sample, five warmup calls","wall_s":wall,"success":len(ok),"failed":len(rows)-len(ok),"status_counts":{str(i):sum(x["status"]==i for x in rows) for i in set(x["status"] for x in rows)},"throughput":len(ok)/wall,"p50_ms":float(np.percentile(lat,50)) if lat else None,"p95_ms":float(np.percentile(lat,95)) if lat else None,"batch_mean":statistics.mean(x["batch_size"] for x in ok) if ok else None,"prediction_agreement":all(x["prediction"]==s["label"] for x in ok),"raw":rows}
        (ROOT/"benchmarks"/"windows-http-smoke.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if k!="raw"},indent=2));assert len(ok)==200 and result["prediction_agreement"]
if __name__=="__main__":asyncio.run(main())
