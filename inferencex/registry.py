"""SQLite registry and model leases; exact version routing."""
from __future__ import annotations
import asyncio,json,sqlite3,time
from dataclasses import dataclass
from pathlib import Path
from .runtime import digest,load_runtime,warm_input
import numpy as np

class ServiceError(Exception):
    def __init__(self,code:int,message:str): self.code=code;self.message=message;super().__init__(message)

@dataclass
class Loaded:
    meta:dict
    runtime:object|None=None
    state:str="registered"
    leases:int=0
    error:str|None=None
    load_ms:float|None=None

class Registry:
    def __init__(self,artifact_root:Path,db_path:Path):
        self.root=artifact_root.resolve();self.lock=asyncio.Lock();self.condition=asyncio.Condition(self.lock)
        self.db=sqlite3.connect(db_path);self.db.execute("CREATE TABLE IF NOT EXISTS models(id TEXT,version TEXT,metadata TEXT,PRIMARY KEY(id,version))")
        self.db.execute("CREATE TABLE IF NOT EXISTS benchmarks(id TEXT PRIMARY KEY,report TEXT)")
        self.db.commit();self.allowed={}
        self.refresh_manifest()
        self.items={}
        for mid,ver,meta in self.db.execute("SELECT id,version,metadata FROM models"):
            self.items[(mid,ver)]=Loaded(json.loads(meta))
    def refresh_manifest(self):
        path=self.root/"manifest.json"
        if not path.is_file():return
        values=json.loads(path.read_text(encoding="utf-8"))
        self.allowed={(m["id"],m["version"]):m for m in values}
    def approved_path(self,m):
        p=self.root/m["artifact"]
        if p.name!=m["artifact"] or p.is_symlink() or p.resolve().parent!=self.root or not p.is_file() or p.stat().st_size>320*1024*1024:
            raise ServiceError(400,"Artifact outside approved store or invalid")
        if digest(p)!=m["sha256"]:raise ServiceError(409,"Artifact checksum mismatch")
        for side in m.get("sidecars",[]):
            q=self.root/side["artifact"]
            if q.name!=side["artifact"] or q.is_symlink() or q.resolve().parent!=self.root or not q.is_file() or q.stat().st_size>8*1024*1024 or digest(q)!=side["sha256"]:
                raise ServiceError(409,"Sidecar validation failed")
        return p
    async def register(self,mid,version):
        async with self.lock:
            key=(mid,version)
            self.refresh_manifest()
            if key not in self.allowed:raise ServiceError(400,"Only trusted manifest artifacts can be registered")
            m=self.allowed[key];await asyncio.to_thread(self.approved_path,m)
            if key not in self.items:
                self.db.execute("INSERT INTO models VALUES(?,?,?)",(mid,version,json.dumps(m)));self.db.commit()
                self.items[key]=Loaded(dict(m))
            return self.describe(self.items[key])
    def get(self,mid,version):
        item=self.items.get((mid,version))
        if item is None:raise ServiceError(404,"Unknown model/version")
        return item
    @staticmethod
    def available_device(meta):
        from .runtime import directml_available
        import torch
        device=meta.get("device","cpu")
        return device=="cpu" or (device=="cuda:0" and torch.cuda.is_available()) or (device=="dml:0" and directml_available())
    @staticmethod
    def describe(item):
        return dict(item.meta,state=item.state,leases=item.leases,load_ms=item.load_ms,error=item.error,device_available=Registry.available_device(item.meta))
    async def list(self):
        async with self.lock:return [self.describe(x) for x in self.items.values()]
    async def load(self,mid,version):
        async with self.condition:
            item=self.get(mid,version)
            if item.state=="ready":return self.describe(item)
            if item.meta.get("device","cpu").startswith("cuda"):
                from .runtime import checked_device
                try:checked_device(item.meta["device"])
                except ValueError as e:raise ServiceError(409,str(e))
            if item.meta.get("device")=="dml:0":
                from .runtime import directml_available
                if not directml_available():raise ServiceError(409,"DirectML GPU provider unavailable; no CPU fallback")
            if item.state in {"loading","draining"}:raise ServiceError(409,"Model lifecycle busy")
            if sum(x.state in {"ready","loading","draining"} for x in self.items.values())>=3:raise ServiceError(503,"Loaded model cap reached")
            item.state="loading";item.error=None
        rt=None
        try:
            def initialize():
                p=self.approved_path(item.meta);r=load_runtime(item.meta["runtime"],p,item.meta)
                try:r.infer_batch(warm_input(item.meta))
                except Exception: r.close();raise
                return r
            start=time.perf_counter();rt=await asyncio.to_thread(initialize)
            async with self.condition:
                item.runtime=rt;item.state="ready";item.load_ms=(time.perf_counter()-start)*1000;return self.describe(item)
        except Exception:
            if rt:rt.close()
            async with self.condition:item.state="failed";item.error="Artifact validation or runtime initialization failed"
            raise ServiceError(409,item.error)
    async def acquire(self,mid,version):
        async with self.condition:
            item=self.get(mid,version)
            if item.state!="ready":raise ServiceError(503,"Exact model version is not ready")
            item.leases+=1;return item
    async def release(self,item):
        async with self.condition:
            if item.leases<=0:raise RuntimeError("Lease underflow")
            item.leases-=1;self.condition.notify_all()
    async def unload(self,mid,version,timeout=10):
        async with self.condition:
            item=self.get(mid,version)
            if item.state in {"registered","unloaded","failed"}:return self.describe(item)
            if item.state!="ready":raise ServiceError(409,"Model lifecycle busy")
            item.state="draining"
            try:await asyncio.wait_for(self.condition.wait_for(lambda:item.leases==0),timeout)
            except TimeoutError:item.state="ready";raise ServiceError(409,"Drain deadline exceeded; still ready")
            runtime=item.runtime;item.runtime=None
            try:
                if runtime:await asyncio.to_thread(runtime.close)
            finally:item.state="unloaded"
            return self.describe(item)
    async def remove(self,mid,version):
        async with self.condition:
            item=self.get(mid,version)
            if item.runtime or item.leases or item.state in {"loading","draining"}:raise ServiceError(409,"Unload model before removal")
            self.db.execute("DELETE FROM models WHERE id=? AND version=?",(mid,version));self.db.commit()
            del self.items[(mid,version)]
    async def close(self):
        for item in self.items.values():
            if item.runtime and item.leases==0: await asyncio.to_thread(item.runtime.close);item.runtime=None
        self.db.close()
