"""Bounded real CPU engine benchmark with raw samples and explicit scope."""
from __future__ import annotations
import asyncio,csv,json,platform,sys,time,uuid
from collections import Counter
from pathlib import Path
import numpy as np
import psutil
from .registry import Registry,ServiceError
from .engine import Engine
from .artifacts import mnist

def stats(values):
    if not values:return {}
    return {"p50":float(np.percentile(values,50)),"p90":float(np.percentile(values,90)),"p95":float(np.percentile(values,95)),"p99":float(np.percentile(values,99)),"mean":float(np.mean(values)),"min":min(values),"max":max(values)}

async def run_benchmark(root:Path,version="torch-fp32",concurrency=10,batch_size=8,duration=3,warmup=1,max_wait_ms=5,cancel=None,progress=None,model_id="digit-cnn"):
    if not 1<=concurrency<=100 or not 1<=batch_size<=32 or not .2<=duration<=30 or not 0<=warmup<=10:raise ValueError("Benchmark configuration outside limits")
    reg=Registry(root/"models",Path(":memory:"));await reg.register(model_id,version);meta=await reg.load(model_id,version)
    engine=Engine(reg,max_queue=128,max_batch=batch_size,max_wait_ms=max_wait_ms);await engine.start()
    task=meta.get("task","mnist")
    if task=="mnist":
        x,_=await asyncio.to_thread(mnist,False,root);x=x[:256];seed="fixed first 256 MNIST held-out inputs"
    elif task=="sentiment":
        x=[{"text":t} for t in ("The movie was excellent.","I disliked the film.","An average experience.","The acting was wonderful.","The ending was disappointing.")]
        seed="fixed English sample sentences; throughput only, not accuracy"
    else:
        import base64,io
        from PIL import Image
        rng=np.random.default_rng(2026);x=[]
        for i in range(8):
            a=rng.integers(0,256,(256,256,3),dtype=np.uint8);buf=io.BytesIO();Image.fromarray(a).save(buf,format="JPEG",quality=50)
            x.append({"image":base64.b64encode(buf.getvalue()).decode("ascii")})
        seed="8 fixed synthetic JPEGs; throughput only, not accuracy"
    raw=[];totals=Counter();process=psutil.Process();cpu=process.cpu_times();rss_start=process.memory_info().rss;peak=rss_start
    try:
        async def trial(seconds,record):
            nonlocal peak
            start=time.monotonic();end=start+seconds
            async def client(j):
                nonlocal peak
                i=j
                while time.monotonic()<end and not(cancel and cancel.is_set()):
                    t=time.perf_counter();error=None;out=None
                    try:out=await engine.infer(model_id,version,x[i%len(x)],5000)
                    except ServiceError as e:error=e.code
                    elapsed=(time.perf_counter()-t)*1000
                    if record:totals["ok" if error is None else str(error)]+=1
                    if record and len(raw)<100000:raw.append({"status":"ok" if error is None else "error","http_equivalent_code":error,"client_ms":elapsed,"queue_ms":None if out is None else out["queue_ms"],"execution_ms":None if out is None else out["execution_ms"],"batch_size":None if out is None else out["batch_size"]})
                    i+=concurrency
                    if record and i%64==j:
                        peak=max(peak,process.memory_info().rss)
                        if progress:progress(min(99,int((time.monotonic()-start)/seconds*100)))
            await asyncio.gather(*(client(j) for j in range(concurrency)))
            return time.monotonic()-start
        if warmup:await trial(warmup,False)
        start_cpu=process.cpu_times();start_rss=process.memory_info().rss
        wall=await trial(duration,True);end_cpu=process.cpu_times();peak=max(peak,process.memory_info().rss)
        ok=[r for r in raw if r["status"]=="ok"];bad=[r for r in raw if r["status"]!="ok"]
        counts={k:v for k,v in totals.items() if k!="ok"};success=totals["ok"];failed=sum(counts.values())
        report={"status":"cancelled" if cancel and cancel.is_set() else "complete","scope":"Direct asynchronous engine client latency, including admission, queue and output mapping; excludes HTTP serialization. Fresh in-memory registry and independent model runtime. CPU/GPU resource contention and input decoding may affect results.","version":version,"model_id":model_id,"task":task,"device":meta["device"],"runtime":meta["runtime"],"precision":meta["precision"],"model_bytes":meta["size_bytes"],"model_sha256":meta["sha256"],"load_ms":meta["load_ms"],"hardware":{"os":platform.platform(),"cpu":platform.processor(),"logical_cpus":psutil.cpu_count(),"physical_cpus":psutil.cpu_count(logical=False),"ram_bytes":psutil.virtual_memory().total,"python":sys.version},"config":{"concurrency":concurrency,"max_batch":batch_size,"max_wait_ms":max_wait_ms,"warmup_seconds":warmup,"duration_seconds":duration,"workers":1,"seed":seed},"wall_seconds":wall,"success":success,"failed":failed,"error_counts":counts,"throughput":success/max(wall,.001),"success_rate":success/max(success+failed,1),"raw_truncated":success+failed>len(raw),"raw_samples":len(raw),"client_ms":stats([r["client_ms"] for r in raw]),"queue_ms":stats([r["queue_ms"] for r in ok]),"execution_ms":stats([r["execution_ms"] for r in ok]),"actual_batch_size":stats([r["batch_size"] for r in ok]),"cpu_percent_of_one_core":100*((end_cpu.user+end_cpu.system)-(start_cpu.user+start_cpu.system))/max(wall,.001),"rss_before":start_rss,"rss_peak_sampled":peak,"raw":raw}
        return report
    finally:
        await engine.close();await reg.close()

def csv_text(report):
    import io
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=["status","http_equivalent_code","client_ms","queue_ms","execution_ms","batch_size"]);w.writeheader();w.writerows(report.get("raw",[]));return s.getvalue()

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--model",default="digit-cnn");p.add_argument("--version",default="torch-fp32");p.add_argument("--batch",type=int,default=8);p.add_argument("--concurrency",type=int,default=10);p.add_argument("--duration",type=float,default=3);p.add_argument("--warmup",type=float,default=1);p.add_argument("--output",required=True);a=p.parse_args()
    from .artifacts import ROOT
    import torch;torch.set_num_threads(2)
    report=asyncio.run(run_benchmark(ROOT,a.version,a.concurrency,a.batch,a.duration,a.warmup,model_id=a.model));dest=Path(a.output);dest.write_text(json.dumps(report,indent=2),encoding="utf-8")
    dest.with_suffix(".csv").write_text(csv_text(report),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k!="raw"},indent=2))
