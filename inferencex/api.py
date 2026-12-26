"""FastAPI local-first service. UI session is trusted local only."""
from __future__ import annotations
import asyncio, argparse, hmac, json, os, secrets, sys, time, uuid, shutil
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
import numpy as np
import psutil,torch
from fastapi import FastAPI,Request,Depends,HTTPException
from fastapi.responses import JSONResponse,HTMLResponse,PlainTextResponse,Response
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel,Field,conlist,model_validator
from .artifacts import ROOT,mnist
from .registry import Registry,ServiceError
from .engine import Engine
from .runtime import device_status,directml_available
from .benchmark import run_benchmark,csv_text
from . import __version__

class Version(BaseModel):
    version:str=Field(min_length=1,max_length=50)
class Register(Version):
    model_id:str=Field(min_length=1,max_length=50)
class Infer(Version):
    pixels:Annotated[list[float],Field(min_length=784,max_length=784)]|None=None
    image:Annotated[str,Field(min_length=8,max_length=120000)]|None=None
    text:Annotated[str,Field(min_length=1,max_length=1000)]|None=None
    @model_validator(mode="after")
    def one_input(self):
        if sum(x is not None for x in (self.pixels,self.image,self.text))!=1:raise ValueError("Exactly one input payload is required")
        return self
    def payload(self):
        return self.pixels if self.pixels is not None else {"image":self.image} if self.image is not None else {"text":self.text}
    timeout_ms:int=Field(default=5000,ge=1,le=30000)
class Bench(Version):
    model_id:str=Field(default="digit-cnn",min_length=1,max_length=50)
    concurrency:int=Field(default=10,ge=1,le=100)
    batch_size:int=Field(default=8,ge=1,le=32)
    duration:float=Field(default=3,ge=.2,le=30)
    warmup:float=Field(default=1,ge=0,le=10)
    max_wait_ms:float=Field(default=5,ge=0,le=100)
class Optimize(BaseModel):
    target:str=Field(default="onnx-int8",pattern="^(onnx-fp32|onnx-int8)$")

def read_tokens(data):
    path=data/"tokens.json"
    if not path.exists():
        path.write_text(json.dumps({"admin":secrets.token_urlsafe(32),"infer":secrets.token_urlsafe(32)}),encoding="utf-8")
    tokens=json.loads(path.read_text())
    return {"admin":os.environ.get("INFERENCEX_ADMIN_TOKEN",tokens["admin"]),"infer":os.environ.get("INFERENCEX_INFER_TOKEN",tokens["infer"])}

class LocalGuard:
    def __init__(self,app,max_body=128*1024):self.app=app;self.max_body=max_body;self.rates={}
    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":return await self.app(scope,receive,send)
        headers={k.decode("latin1").lower():v.decode("latin1") for k,v in scope["headers"]}
        host=headers.get("host","").lower()
        async def fail(code,msg):await JSONResponse({"error":msg},status_code=code)(scope,receive,send)
        if host.split(":")[0] not in {"127.0.0.1","localhost","testserver"}:return await fail(403,"Local host required")
        origin=headers.get("origin")
        if origin and origin not in {"http://"+host,"https://"+host}:return await fail(403,"Origin rejected")
        if headers.get("sec-fetch-site")=="cross-site":return await fail(403,"Cross-site request rejected")
        if scope["path"].startswith("/v1/") or scope["path"]=="/metrics":
            addr=(scope.get("client") or ("local",0))[0];now=time.monotonic()
            q=self.rates.setdefault(addr,deque())
            while q and q[0]<now-1:q.popleft()
            if len(q)>=600:return await fail(429,"Local rate limit exceeded")
            q.append(now)
        if scope["method"] in {"POST","PUT","PATCH","DELETE"}:
            try:n=int(headers.get("content-length","0"))
            except ValueError:return await fail(400,"Invalid content length")
            if n>self.max_body:return await fail(413,"Request too large")
            chunks=[];total=0
            while True:
                m=await receive()
                if m["type"]=="http.disconnect":return
                b=m.get("body",b"");chunks.append(b);total+=len(b)
                if total>self.max_body:return await fail(413,"Request too large")
                if not m.get("more_body",False):break
            body=b"".join(chunks);sent=False
            async def replay():
                nonlocal sent
                if not sent:sent=True;return {"type":"http.request","body":body,"more_body":False}
                return await receive()
            return await self.app(scope,replay,send)
        return await self.app(scope,receive,send)

def create_app(root=ROOT,data_dir=None,auto_load=True,allow_local_ui=True):
    root=Path(root);data=Path(data_dir or root/".inferencex");data.mkdir(parents=True,exist_ok=True)
    tokens=read_tokens(data);ui_token=secrets.token_urlsafe(32);jobs={};optjobs={};sample_cache=None
    def role(req):
        auth=req.headers.get("authorization","")
        if auth.startswith("Bearer "):
            supplied=auth[7:]
            for name,key in tokens.items():
                if hmac.compare_digest(supplied,key):return name
        if allow_local_ui and req.headers.get("x-ix-ui")=="1" and hmac.compare_digest(req.cookies.get("ix_local",""),ui_token):return "admin"
        raise HTTPException(401,"Authentication required")
    def admin(req:Request):
        if role(req)!="admin":raise HTTPException(403,"Admin permission required")
    def authenticated(req:Request):return role(req)
    @asynccontextmanager
    async def life(app):
        torch.set_num_threads(2)
        reg=Registry(root/"models",data/"registry.sqlite");engine=Engine(reg);await engine.start()
        app.state.reg=reg;app.state.engine=engine
        if auto_load:
            for mid,version in reg.allowed:
                await reg.register(mid,version)
            if ("digit-cnn","torch-fp32") in reg.allowed:await reg.load("digit-cnn","torch-fp32")
        app.state.started=time.time()
        yield
        for j in jobs.values():
            if j.get("task") and not j["task"].done():j["cancel"].set()
        await asyncio.gather(*(j["task"] for j in jobs.values() if j.get("task")),return_exceptions=True)
        for j in optjobs.values():
            if j.get("task") and not j["task"].done():await j["task"]
        await engine.close();await reg.close()
    app=FastAPI(title="InferenceX",version=__version__,lifespan=life,docs_url=None)
    app.add_middleware(LocalGuard)
    @app.exception_handler(ServiceError)
    async def service_error(req,exc):return JSONResponse({"error":exc.message},status_code=exc.code)
    @app.exception_handler(RequestValidationError)
    async def validation(req,exc):return JSONResponse({"error":"Input schema validation failed"},status_code=422)
    @app.exception_handler(HTTPException)
    async def http_error(req,exc):return JSONResponse({"error":str(exc.detail)},status_code=exc.status_code)
    @app.get("/health")
    async def health():return {"status":"ok","version":__version__,"cuda_available":torch.cuda.is_available(),"directml_available":directml_available()}
    @app.get("/ready")
    async def ready():
        ok=any(x["state"]=="ready" for x in await app.state.reg.list());return JSONResponse({"ready":ok},status_code=200 if ok else 503)
    @app.get("/v1/models",dependencies=[Depends(authenticated)])
    async def models():
        reg=app.state.reg;reg.refresh_manifest()
        return {"models":await reg.list(),"available":[dict(m,device_available=reg.available_device(m)) for m in reg.allowed.values()]}
    @app.post("/v1/models/register",dependencies=[Depends(admin)])
    async def register(v:Register):return await app.state.reg.register(v.model_id,v.version)
    @app.post("/v1/models/{mid}/load",dependencies=[Depends(admin)])
    async def load(mid:str,v:Version):return await app.state.reg.load(mid,v.version)
    @app.post("/v1/models/{mid}/unload",dependencies=[Depends(admin)])
    async def unload(mid:str,v:Version):return await app.state.reg.unload(mid,v.version)
    @app.delete("/v1/models/{mid}",dependencies=[Depends(admin)])
    async def remove(mid:str,version:str):await app.state.reg.remove(mid,version);return {"removed":True}
    @app.post("/v1/models/{mid}/infer",dependencies=[Depends(authenticated)])
    async def infer(mid:str,v:Infer,req:Request):
        work=asyncio.create_task(app.state.engine.infer(mid,v.version,v.payload(),v.timeout_ms))
        try:
            while not work.done():
                if await req.is_disconnected():work.cancel();raise HTTPException(499,"Client disconnected")
                await asyncio.wait({work},timeout=.05)
            return await work
        finally:
            if not work.done():work.cancel()
    @app.get("/v1/requests",dependencies=[Depends(admin)])
    async def requests():return [app.state.engine.public(r) for r in reversed(app.state.engine.rows.values())]
    @app.get("/v1/requests/{rid}",dependencies=[Depends(admin)])
    async def request(rid:str):
        row=app.state.engine.rows.get(rid)
        if not row:raise HTTPException(404,"Unknown request")
        return app.state.engine.public(row)
    @app.post("/v1/requests/{rid}/cancel",dependencies=[Depends(admin)])
    async def cancel(rid:str):return await app.state.engine.cancel(rid)
    @app.get("/v1/monitoring/overview",dependencies=[Depends(admin)])
    async def overview():return dict(app.state.engine.overview(),models=await app.state.reg.list())
    @app.get("/v1/system/resources",dependencies=[Depends(admin)])
    async def resources():
        m=psutil.virtual_memory();p=psutil.Process()
        return {"cpu_percent":psutil.cpu_percent(interval=None),"cpu_logical":psutil.cpu_count(),"cpu_physical":psutil.cpu_count(logical=False),"ram_total":m.total,"ram_used":m.used,"process_rss":p.memory_info().rss,**(await asyncio.to_thread(device_status)),"queue":len(app.state.engine.queue),"queue_capacity":app.state.engine.max_queue}
    @app.get("/v1/logs",dependencies=[Depends(admin)])
    async def logs():return list(reversed(app.state.engine.logs))
    @app.get("/v1/sample",dependencies=[Depends(authenticated)])
    async def sample(index:int=0):
        nonlocal sample_cache
        if not 0<=index<10000:raise HTTPException(422,"Invalid MNIST sample index")
        if sample_cache is None:sample_cache=await asyncio.to_thread(mnist,False,root)
        x,y=sample_cache;return {"pixels":x[index].reshape(-1).tolist(),"label":int(y[index]),"index":index,"dataset":"official MNIST held-out test"}
    def clean_job(j):return {k:v for k,v in j.items() if k not in {"task","cancel"}}
    @app.post("/v1/benchmarks",dependencies=[Depends(admin)])
    async def benchmark(v:Bench):
        if any(j["status"]=="running" for j in jobs.values()) or any(j["status"]=="running" for j in optjobs.values()):raise HTTPException(409,"One resource-intensive job at a time")
        if (v.model_id,v.version) not in app.state.reg.allowed:raise HTTPException(400,"Unknown trusted model version")
        if app.state.reg.db.execute("SELECT COUNT(*) FROM benchmarks").fetchone()[0]>=100:raise HTTPException(409,"100 saved reports reached; export before managing local history")
        if len(jobs)>=130:raise HTTPException(409,"Job history cap reached; restart local service")
        bid=uuid.uuid4().hex;j={"id":bid,"status":"running","progress":0,"config":v.model_dump(),"cancel":asyncio.Event()};jobs[bid]=j
        async def run():
            try:
                report=await run_benchmark(root,v.version,v.concurrency,v.batch_size,v.duration,v.warmup,v.max_wait_ms,j["cancel"],lambda pct:j.update(progress=pct),model_id=v.model_id)
                j.update(status=report["status"],progress=100,report={k:r for k,r in report.items() if k!="raw"})
                app.state.reg.db.execute("INSERT INTO benchmarks VALUES(?,?)",(bid,json.dumps(report)));app.state.reg.db.commit()
            except Exception:j.update(status="failed",error="Benchmark execution failed; check artifact or runtime")
        j["task"]=asyncio.create_task(run());return clean_job(j)
    @app.get("/v1/benchmarks",dependencies=[Depends(admin)])
    async def benchmarks():
        saved=[{"id":bid,"status":json.loads(rep)["status"],"report":{k:v for k,v in json.loads(rep).items() if k!="raw"}} for bid,rep in app.state.reg.db.execute("SELECT id,report FROM benchmarks ORDER BY rowid DESC LIMIT 30")]
        return [clean_job(j) for j in jobs.values() if j["status"] in {"running","failed"}]+saved
    @app.get("/v1/benchmarks/{bid}",dependencies=[Depends(admin)])
    async def bench_status(bid:str):
        if bid in jobs:return clean_job(jobs[bid])
        row=app.state.reg.db.execute("SELECT report FROM benchmarks WHERE id=?",(bid,)).fetchone()
        if not row:raise HTTPException(404,"Unknown benchmark")
        rep=json.loads(row[0]);return {"id":bid,"status":rep["status"],"report":{k:v for k,v in rep.items() if k!="raw"}}
    @app.post("/v1/benchmarks/{bid}/cancel",dependencies=[Depends(admin)])
    async def bench_cancel(bid:str):
        if bid not in jobs or jobs[bid]["status"]!="running":raise HTTPException(409,"No running benchmark")
        jobs[bid]["cancel"].set();return {"status":"cancelling"}
    @app.get("/v1/benchmarks/{bid}/export",dependencies=[Depends(admin)])
    async def export(bid:str,format:str="json"):
        row=app.state.reg.db.execute("SELECT report FROM benchmarks WHERE id=?",(bid,)).fetchone()
        if not row:raise HTTPException(404,"Unknown benchmark")
        if format=="csv":return Response(csv_text(json.loads(row[0])),media_type="text/csv",headers={"Content-Disposition":f'attachment; filename="benchmark-{bid}.csv"'})
        if format!="json":raise HTTPException(422,"Unsupported format")
        return Response(row[0],media_type="application/json",headers={"Content-Disposition":f'attachment; filename="benchmark-{bid}.json"'})
    @app.get("/v1/optimization/report",dependencies=[Depends(admin)])
    async def opt_report():
        path=root/"benchmarks"/"optimization.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    @app.post("/v1/models/{mid}/optimize",dependencies=[Depends(admin)])
    async def optimize(mid:str,v:Optimize):
        if mid!="digit-cnn":raise HTTPException(400,"Optimization supported only for digit-cnn")
        if any(j["status"]=="running" for j in optjobs.values()) or any(j["status"]=="running" for j in jobs.values()):raise HTTPException(409,"One resource-intensive job at a time")
        if len(optjobs)>=20:raise HTTPException(409,"Optimization history cap reached for this process")
        oid=uuid.uuid4().hex;j={"id":oid,"status":"running","target":v.target};optjobs[oid]=j
        async def run():
            try:
                scratch=data/"optimization"/oid
                def prepare():
                    for sub in ("models","data","benchmarks"): (scratch/sub).mkdir(parents=True)
                    shutil.copy2(root/"models"/"digit-cnn.pt",scratch/"models"/"digit-cnn.pt")
                    for p in (root/"data").glob("*.gz"):shutil.copy2(p,scratch/"data"/p.name)
                await asyncio.to_thread(prepare)
                proc=await asyncio.create_subprocess_exec(sys.executable,"-m","inferencex.artifacts","--root",str(scratch),cwd=root,stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
                try:await asyncio.wait_for(proc.wait(),120)
                except TimeoutError:proc.kill();await proc.wait();raise
                if proc.returncode:raise RuntimeError("Optimization failed")
                report=json.loads((scratch/"benchmarks"/"optimization.json").read_text(encoding="utf-8"));j.update(status="complete",report=report)
            except Exception:j.update(status="failed",error="Optimization failed; original artifacts unchanged")
        j["task"]=asyncio.create_task(run());return clean_job(j)
    @app.get("/v1/optimization/jobs/{oid}",dependencies=[Depends(admin)])
    async def opt_status(oid:str):
        if oid not in optjobs:raise HTTPException(404,"Unknown job")
        return clean_job(optjobs[oid])
    @app.get("/metrics",dependencies=[Depends(admin)])
    async def metrics():
        o=app.state.engine.overview();lines=["# TYPE inferencex_request_transitions_total counter"]
        for state,count in o["counts"].items():lines.append('inferencex_request_transitions_total{state="'+state+'"} '+str(count))
        for key in ("queue_depth","active","throughput","p95_ms"):
            if o[key] is not None:lines.append("inferencex_"+key+" "+str(o[key]))
        return PlainTextResponse("\n".join(lines)+"\n",media_type="text/plain; version=0.0.4")
    @app.get("/docs",response_class=HTMLResponse,include_in_schema=False)
    async def local_api_reference():
        path=root/"frontend"/"dist"/"api-reference.html"
        if not path.is_file():path=root/"frontend"/"public"/"api-reference.html"
        if not path.is_file():raise HTTPException(503,"Build the frontend to access the API reference")
        return HTMLResponse(path.read_text(encoding="utf-8"),headers={"Content-Security-Policy":"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'","Cache-Control":"no-store"})
    # The same-origin local-only UI cookie is a convenience in a trusted single-user environment.
    dist=root/"frontend"/"dist"
    if dist.exists():
        app.mount("/assets",StaticFiles(directory=dist/"assets"),name="assets")
        @app.get("/",response_class=HTMLResponse)
        async def home(req:Request):
            response=HTMLResponse((dist/"index.html").read_text(encoding="utf-8"))
            if allow_local_ui:response.set_cookie("ix_local",ui_token,httponly=True,samesite="strict",secure=False,max_age=86400)
            return response
    return app

def main():
    import uvicorn
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8008);p.add_argument("--data-dir",type=Path,default=None);p.add_argument("--no-local-ui",action="store_true");args=p.parse_args()
    uvicorn.run(create_app(data_dir=args.data_dir,allow_local_ui=not args.no_local_ui),host="127.0.0.1",port=args.port,access_log=False)
if __name__=="__main__":main()
