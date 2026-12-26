"""Independent bounded FIFO scheduler with compatibility-key dynamic batching."""
from __future__ import annotations
import asyncio, time, uuid
from collections import deque, OrderedDict, Counter
from dataclasses import dataclass
import numpy as np
from .runtime import batch_outputs,prepare_request,tensor
from .registry import ServiceError

TERMINAL={"completed","failed","cancelled","timed_out","rejected"}
@dataclass
class Request:
    id:str
    item:object
    pixels:np.ndarray
    key:tuple
    accepted:float
    deadline:float
    future:asyncio.Future
    row:dict

class Engine:
    def __init__(self,registry,max_queue=128,max_batch=8,max_wait_ms=5,history_limit=1000):
        if not 1<=max_queue<=512 or not 1<=max_batch<=32 or not 0<=max_wait_ms<=100:raise ValueError("Invalid scheduler capacity")
        self.registry=registry;self.max_queue=max_queue;self.max_batch=max_batch;self.wait=max_wait_ms/1000
        self.condition=asyncio.Condition();self.queue=deque();self.running=0;self.preparing=0;self.accepting=True
        self.active={};self.rows=OrderedDict();self.history_limit=history_limit;self.counts=Counter();self.samples=deque(maxlen=2000);self.logs=deque(maxlen=500);self.batches=deque(maxlen=300);self.started=time.monotonic();self.worker=None
    async def start(self):
        if self.worker is None:self.worker=asyncio.create_task(self._worker())
    def record(self,row,state,code=None):
        if row["state"] in TERMINAL:return False
        row["state"]=state;row["updated_at"]=time.time()
        if state in TERMINAL:
            self.counts[state]+=1;row["total_ms"]=(time.monotonic()-row["_start"])*1000
            if code:row["error"]=code
            self.samples.append({k:row.get(k) for k in ("state","total_ms","queue_ms","execution_ms","batch_size","updated_at")})
        self.logs.append({"time":time.time(),"level":"ERROR" if state=="failed" else "WARN" if state in {"rejected","timed_out"} else "INFO","event":"request."+state,"request_id":row["id"],"model":row["model"],"version":row["version"],"code":code})
        return True
    def public(self,row):return {k:v for k,v in row.items() if not k.startswith("_")}
    def finish(self,r,state,code=None,result=None):
        if self.record(r.row,state,code):
            if not r.future.done():r.future.set_result((state,result,code))
    async def infer(self,mid,version,pixels,timeout_ms=5000):
        # Validate legacy numeric digit input before admission; typed tasks use their loaded adapter.
        a=None
        if not isinstance(pixels,dict):
            try:a=tensor(pixels)
            except (ValueError,TypeError,OverflowError) as e:raise ServiceError(422,str(e))
        if not 1<=timeout_ms<=30000:raise ServiceError(422,"Deadline out of range")
        now=time.monotonic();rid=uuid.uuid4().hex;row={"id":rid,"model":mid,"version":version,"state":"received","_start":now,"created_at":time.time(),"queue_ms":None,"execution_ms":None,"batch_size":None,"batch_id":None}
        self.rows[rid]=row;self.counts["received"]+=1
        # Retain at most history_limit terminal rows plus bounded live requests.
        while len(self.rows)>self.history_limit:
            key=next((k for k,v in self.rows.items() if v["state"] in TERMINAL),None)
            if key is None:break
            self.rows.pop(key)
        self.record(row,"validated")
        try:item=await self.registry.acquire(mid,version)
        except ServiceError as e:self.record(row,"rejected","model_not_ready");raise
        try:
            if a is None:
                async with self.condition:
                    if not self.accepting or self.preparing+len(self.queue)>=self.max_queue or self.preparing>=8:
                        raise ServiceError(429,"Preprocessing capacity reached")
                    self.preparing+=1
                try:
                    a=await asyncio.to_thread(prepare_request,item.meta,pixels,item.runtime)
                finally:
                    async with self.condition:self.preparing-=1
            elif item.meta.get("task","mnist")!="mnist":
                raise ValueError("Use a typed input object for this model")
        except ServiceError:
            self.record(row,"rejected","preprocessing_capacity");await self.registry.release(item);raise
        except (ValueError,TypeError,OverflowError) as e:
            self.record(row,"rejected","input_validation");await self.registry.release(item);raise ServiceError(422,str(e))
        except BaseException:
            self.record(row,"cancelled","preprocessing_cancelled");await self.registry.release(item);raise
        row["device"]=item.meta["device"];row["task"]=item.meta.get("task","mnist")
        fut=asyncio.get_running_loop().create_future();key=(mid,version,item.meta["runtime"],item.meta["device"],a.shape,str(a.dtype));r=Request(rid,item,a,key,now,now+timeout_ms/1000,fut,row)
        admitted=False
        try:
            async with self.condition:
                if not self.accepting or len(self.queue)>=self.max_queue:
                    self.record(row,"rejected","queue_capacity");raise ServiceError(429,"Queue full or shutting down")
                self.queue.append(r);admitted=True;self.record(row,"queued");self.condition.notify()
            try:state,out,error=await asyncio.wait_for(asyncio.shield(fut),max(0,r.deadline-time.monotonic()))
            except TimeoutError:
                self.finish(r,"timed_out","deadline");raise ServiceError(504,"Request deadline exceeded")
            if state=="completed":return {"request_id":rid,"model_id":mid,"model_version":version,"output":out,"device":item.meta["device"],"task":item.meta.get("task","mnist"),**{k:row[k] for k in ("queue_ms","execution_ms","total_ms","batch_id","batch_size")}}
            raise ServiceError(504 if state=="timed_out" else 409 if state=="cancelled" else 503,error or state)
        except asyncio.CancelledError:
            self.finish(r,"cancelled","client_cancelled");raise
        finally:
            if not admitted:await self.registry.release(item)
    async def cancel(self,rid):
        row=self.rows.get(rid)
        if row is None:raise ServiceError(404,"Request not found")
        # queued requests are explicitly cancelled; native calls remain non-preemptible
        async with self.condition:
            for r in self.queue:
                if r.id==rid:self.finish(r,"cancelled","explicit_cancel");self.condition.notify();return self.public(row)
            if rid in self.active:
                self.finish(self.active[rid],"cancelled","explicit_cancel");return self.public(row)
        return self.public(row)
    active:dict
    async def _worker(self):
        self.active={}
        while True:
            discarded=[];batch=[]
            async with self.condition:
                while not self.queue and self.accepting:await self.condition.wait()
                if not self.queue and not self.accepting:return
                while self.queue:
                    first=self.queue.popleft()
                    if first.row["state"] in TERMINAL or first.deadline<=time.monotonic():
                        self.finish(first,"timed_out","deadline");discarded.append(first);continue
                    batch=[first];self.active[first.id]=first;key=first.key;break
                if batch:
                    cutoff=min(first.accepted+self.wait,first.deadline)
                    while True:
                        # scan bounded deque for matching lane, keeping other lanes in arrival order
                        for r in list(self.queue):
                            if r.row["state"] in TERMINAL or r.deadline<=time.monotonic():
                                self.queue.remove(r);self.finish(r,"timed_out","deadline");discarded.append(r)
                            elif r.key==key and len(batch)<self.max_batch:
                                self.queue.remove(r);batch.append(r);self.active[r.id]=r;cutoff=min(cutoff,r.deadline)
                        if len(batch)>=self.max_batch or time.monotonic()>=cutoff or not self.accepting:break
                        try:await asyncio.wait_for(self.condition.wait(),max(0,cutoff-time.monotonic()))
                        except TimeoutError:break
                for r in list(batch):
                    if r.row["state"] in TERMINAL or r.deadline<=time.monotonic():
                        self.finish(r,"timed_out","deadline");discarded.append(r);batch.remove(r);self.active.pop(r.id,None)
                self.running=len(batch)
            for r in discarded:await self.registry.release(r.item)
            if not batch:continue
            bid=uuid.uuid4().hex[:12];stamp=time.monotonic()
            for r in batch:
                r.row.update(batch_id=bid,batch_size=len(batch),queue_ms=(stamp-r.accepted)*1000)
                self.record(r.row,"batched");self.record(r.row,"executing")
            try:
                def execute():
                    x=np.stack([r.pixels for r in batch]);return batch_outputs(batch[0].item.runtime,x)
                result=await asyncio.to_thread(execute)
                elapsed=(time.monotonic()-stamp)*1000
                if len(result)!=len(batch):raise RuntimeError("Output count mismatch")
                self.batches.append({"id":bid,"size":len(batch),"execution_ms":elapsed,"model":batch[0].row["model"],"time":time.time()})
                for i,r in enumerate(batch):
                    r.row["execution_ms"]=elapsed
                    if time.monotonic()>=r.deadline:self.finish(r,"timed_out","deadline")
                    else:self.finish(r,"completed",result=result[i])
            except Exception:
                for r in batch:self.finish(r,"failed","runtime_execution_failed")
            finally:
                for r in batch:self.active.pop(r.id,None);await self.registry.release(r.item)
                self.running=0
    async def close(self):
        async with self.condition:self.accepting=False;self.condition.notify_all()
        if self.worker is not None:await self.worker;self.worker=None
    def overview(self):
        samples=list(self.samples);complete=[s for s in samples if s["state"]=="completed"]
        def pct(key,q):
            vals=[s[key] for s in complete if s.get(key) is not None]
            return float(np.percentile(vals,q)) if vals else None
        elapsed=max(time.monotonic()-self.started,.001)
        total=sum(self.counts[s] for s in TERMINAL)
        recent=[s for s in samples if time.time()-s["updated_at"]<=60]
        return {"counts":dict(self.counts),"uptime":elapsed,"queue_depth":len(self.queue),"queue_capacity":self.max_queue,"active":self.running,"max_batch":self.max_batch,"throughput":self.counts["completed"]/elapsed,"recent_completed_60s":sum(s["state"]=="completed" for s in recent),"success_rate":self.counts["completed"]/total if total else None,"p50_ms":pct("total_ms",50),"p95_ms":pct("total_ms",95),"p99_ms":pct("total_ms",99),"queue_p95_ms":pct("queue_ms",95),"execution_p95_ms":pct("execution_ms",95),"batches":list(self.batches),"samples":samples[-100:]}
