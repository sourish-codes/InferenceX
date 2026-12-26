import asyncio,json,time
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from inferencex.artifacts import ROOT,mnist
from inferencex.runtime import tensor,predictions,TorchRuntime,OnnxRuntime
from inferencex.registry import Registry,ServiceError
from inferencex.engine import Engine
from inferencex.api import create_app

@pytest.fixture
def paths(tmp_path):
    return ROOT,tmp_path

@pytest.mark.parametrize("bad",[[0]*783,[0]*785,[float("nan")]*784,[-1]*784,[2]*784])
def test_validation(bad):
    with pytest.raises(ValueError):tensor(bad)

def test_parity():
    x,_=mnist(False);x=x[:16]
    a=TorchRuntime(ROOT/"models"/"digit-cnn.pt");b=OnnxRuntime(ROOT/"models"/"digit-cnn-dynamic.onnx");c=OnnxRuntime(ROOT/"models"/"digit-cnn-dynamic-int8.onnx")
    y=a.infer_batch(x);z=b.infer_batch(x);q=c.infer_batch(x)
    assert y.shape==z.shape==q.shape==(16,10)
    assert np.allclose(y,z,atol=1e-4,rtol=1e-4)
    assert np.mean(q.argmax(1)==y.argmax(1))>=.9

@pytest.mark.asyncio
async def test_batch_mapping_and_routes(tmp_path):
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite")
    for v in ("torch-fp32","onnx-fp32"):
        await reg.register("digit-cnn",v);await reg.load("digit-cnn",v)
    eng=Engine(reg,max_batch=4,max_wait_ms=30);await eng.start()
    x,y=mnist(False);a=TorchRuntime(ROOT/"models"/"digit-cnn.pt");exp=a.infer_batch(x[:16]).argmax(1)
    outputs=await asyncio.gather(*(eng.infer("digit-cnn","torch-fp32" if j%2 else "onnx-fp32",x[j],5000) for j in range(16)))
    assert [o["output"]["class"] for o in outputs]==exp.tolist()
    assert max(o["batch_size"] for o in outputs)>1
    for bid in {o["batch_id"] for o in outputs}:
        assert len({o["model_version"] for o in outputs if o["batch_id"]==bid})==1
    assert eng.overview()["counts"]["completed"]==16
    await eng.close()
    assert all(m["leases"]==0 for m in await reg.list())
    await reg.unload("digit-cnn","torch-fp32")
    with pytest.raises(ServiceError):await reg.acquire("digit-cnn","torch-fp32")
    await reg.close()
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite")
    assert len(await reg.list())==2
    assert all(m["state"]=="registered" for m in await reg.list())
    await reg.close()

@pytest.mark.asyncio
async def test_deadline_cancel_and_saturation(tmp_path):
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite")
    await reg.register("digit-cnn","torch-fp32");await reg.load("digit-cnn","torch-fp32")
    item=reg.get("digit-cnn","torch-fp32");orig=item.runtime.infer_batch
    def slow(x):time.sleep(.08);return orig(x)
    item.runtime.infer_batch=slow
    eng=Engine(reg,max_queue=2,max_batch=1,max_wait_ms=0);await eng.start()
    data=np.zeros(784)
    first=asyncio.create_task(eng.infer("digit-cnn","torch-fp32",data,10))
    await asyncio.sleep(.005)
    p=[asyncio.create_task(eng.infer("digit-cnn","torch-fp32",data,5000)) for _ in range(4)]
    result=await asyncio.gather(first,*p,return_exceptions=True)
    assert isinstance(result[0],ServiceError) and result[0].code==504
    assert any(isinstance(r,ServiceError) and r.code==429 for r in result)
    z=asyncio.create_task(eng.infer("digit-cnn","torch-fp32",data,5000))
    await asyncio.sleep(.005);z.cancel()
    with pytest.raises(asyncio.CancelledError):await z
    await eng.close()
    assert item.leases==0
    assert eng.overview()["counts"]["cancelled"]==1
    await reg.close()

@pytest.mark.asyncio
async def test_runtime_failure_and_lease_cleanup(tmp_path):
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite");await reg.register("digit-cnn","torch-fp32");await reg.load("digit-cnn","torch-fp32")
    item=reg.get("digit-cnn","torch-fp32");item.runtime.infer_batch=lambda x: np.zeros((0,10))
    eng=Engine(reg,max_batch=4,max_wait_ms=20);await eng.start()
    results=await asyncio.gather(*(eng.infer("digit-cnn","torch-fp32",np.zeros(784),1000) for _ in range(3)),return_exceptions=True)
    assert all(isinstance(x,ServiceError) and x.code==503 for x in results)
    await eng.close();assert item.leases==0;await reg.close()

def test_api_auth_and_inference(tmp_path):
    app=create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        token=json.loads((tmp_path/"tokens.json").read_text());admin={"Authorization":"Bearer "+token["admin"]};infer={"Authorization":"Bearer "+token["infer"]}
        assert client.get("/health").status_code==200
        assert client.get("/ready").status_code==200
        assert client.get("/v1/models").status_code==401
        assert client.post("/v1/models/register",headers=infer,json={"model_id":"digit-cnn","version":"torch-fp32"}).status_code==403
        assert client.get("/v1/models",headers=admin).status_code==200
        sample=client.get("/v1/sample?index=0",headers=infer).json()
        r=client.post("/v1/models/digit-cnn/infer",headers=infer,json={"version":"torch-fp32","pixels":sample["pixels"]})
        assert r.status_code==200,r.text
        assert r.json()["output"]["class"]==int(TorchRuntime(ROOT/"models"/"digit-cnn.pt").infer_batch(tensor(sample["pixels"])[None]).argmax(1)[0])
        assert client.post("/v1/models/register",headers=admin,json={"model_id":"../evil","version":"x"}).status_code==400
        assert client.post("/v1/models/digit-cnn/infer",headers=infer,json={"version":"torch-fp32","pixels":[0]*783}).status_code==422
        assert client.post("/v1/models/digit-cnn/infer",headers=infer,content="x"*(129*1024)).status_code==413
        assert client.get("/v1/models",headers={**admin,"Origin":"https://evil.example"}).status_code==403
        assert client.get("/v1/models",headers={**admin,"Host":"evil.example"}).status_code==403
        assert client.get("/metrics",headers=admin).status_code==200
        logs=client.get("/v1/logs",headers=admin).text
        assert token["admin"] not in logs and token["infer"] not in logs
        assert client.post("/v1/models/digit-cnn/unload",headers=admin,json={"version":"torch-fp32"}).status_code==200
        assert client.post("/v1/models/digit-cnn/load",headers=admin,json={"version":"torch-fp32"}).status_code==200

@pytest.mark.asyncio
async def test_registry_tamper(tmp_path):
    m=tmp_path/"models";m.mkdir()
    p=m/"weights.pt";p.write_bytes(b"not trusted")
    (m/"manifest.json").write_text(json.dumps([{"id":"digit-cnn","version":"x","runtime":"pytorch","artifact":"weights.pt","sha256":"0"*64}]))
    reg=Registry(m,tmp_path/"test.db")
    with pytest.raises(ServiceError) as e:await reg.register("digit-cnn","x")
    assert e.value.code==409
    await reg.close()

@pytest.mark.asyncio
async def test_partial_batch_and_fifo(tmp_path):
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite")
    await reg.register("digit-cnn","torch-fp32");await reg.load("digit-cnn","torch-fp32")
    e=Engine(reg,max_batch=8,max_wait_ms=10);await e.start()
    a=await e.infer("digit-cnn","torch-fp32",np.zeros(784),1000)
    assert a["batch_size"]==1
    assert a["queue_ms"]>=0 and a["execution_ms"]>=0
    await e.close();await reg.close()

@pytest.mark.asyncio
async def test_unload_drains_active_lease(tmp_path):
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite")
    await reg.register("digit-cnn","torch-fp32");await reg.load("digit-cnn","torch-fp32")
    item=reg.get("digit-cnn","torch-fp32");old=item.runtime.infer_batch
    def slow(x):time.sleep(.06);return old(x)
    item.runtime.infer_batch=slow
    e=Engine(reg,max_batch=1,max_wait_ms=0);await e.start()
    request=asyncio.create_task(e.infer("digit-cnn","torch-fp32",np.zeros(784),1000))
    await asyncio.sleep(.01)
    drain=asyncio.create_task(reg.unload("digit-cnn","torch-fp32"))
    await asyncio.sleep(.01)
    assert item.state=="draining"
    with pytest.raises(ServiceError):await reg.acquire("digit-cnn","torch-fp32")
    assert (await request)["output"] is not None
    assert (await drain)["state"]=="unloaded"
    assert item.leases==0
    await e.close();await reg.close()

def test_benchmark_job_persistence_and_export(tmp_path):
    app=create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        token=json.loads((tmp_path/"tokens.json").read_text());a={"Authorization":"Bearer "+token["admin"]}
        j=client.post("/v1/benchmarks",headers=a,json={"version":"onnx-fp32","concurrency":5,"batch_size":4,"duration":.25,"warmup":0}).json()
        assert j["status"]=="running"
        for _ in range(100):
            status=client.get("/v1/benchmarks/"+j["id"],headers=a).json()
            if status["status"]!="running":break
            time.sleep(.1)
        assert status["status"]=="complete",status
        assert status["report"]["success"]>0 and status["report"]["failed"]==0
        assert client.get("/v1/benchmarks/"+j["id"]+"/export?format=csv",headers=a).status_code==200
        assert client.get("/v1/benchmarks/"+j["id"]+"/export?format=json",headers=a).json()["raw"]
    with TestClient(create_app(data_dir=tmp_path)) as client:
        rows=client.get("/v1/benchmarks",headers=a).json()
        assert any(x["id"]==j["id"] for x in rows)

def test_registry_remove_and_exact_version(tmp_path):
    app=create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        token=json.loads((tmp_path/"tokens.json").read_text());a={"Authorization":"Bearer "+token["admin"]}
        assert client.delete("/v1/models/digit-cnn?version=torch-fp32",headers=a).status_code==409
        assert client.post("/v1/models/digit-cnn/infer",headers=a,json={"version":"unknown-version","pixels":[0]*784}).status_code==404
        assert client.delete("/v1/models/digit-cnn?version=onnx-int8",headers=a).status_code==200
        assert client.post("/v1/models/register",headers=a,json={"model_id":"digit-cnn","version":"onnx-int8"}).status_code==200

@pytest.mark.asyncio
async def test_explicit_cancel_queued_and_executing(tmp_path):
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite")
    await reg.register("digit-cnn","torch-fp32");await reg.load("digit-cnn","torch-fp32")
    item=reg.get("digit-cnn","torch-fp32");old=item.runtime.infer_batch
    def slow(x):time.sleep(.10);return old(x)
    item.runtime.infer_batch=slow
    e=Engine(reg,max_batch=1,max_wait_ms=0);await e.start()
    a=asyncio.create_task(e.infer("digit-cnn","torch-fp32",np.zeros(784),1000))
    for _ in range(50):
        if e.running:break
        await asyncio.sleep(.002)
    active_id=next(iter(e.active))
    b=asyncio.create_task(e.infer("digit-cnn","torch-fp32",np.zeros(784),1000))
    await asyncio.sleep(.005);queued_id=e.queue[0].id
    assert (await e.cancel(active_id))["state"]=="cancelled"
    assert (await e.cancel(queued_id))["state"]=="cancelled"
    for r in await asyncio.gather(a,b,return_exceptions=True):assert isinstance(r,ServiceError) and r.code==409
    await e.close();assert item.leases==0
    assert e.overview()["counts"]["cancelled"]==2;await reg.close()

@pytest.mark.asyncio
async def test_engine_bad_config_and_deadline(tmp_path):
    reg=Registry(ROOT/"models",tmp_path/"state.sqlite")
    for opts in ({"max_queue":0},{"max_batch":33},{"max_wait_ms":-1}):
        with pytest.raises(ValueError):Engine(reg,**opts)
    await reg.register("digit-cnn","torch-fp32");await reg.load("digit-cnn","torch-fp32")
    e=Engine(reg);await e.start()
    with pytest.raises(ServiceError) as err:await e.infer("digit-cnn","torch-fp32",np.zeros(784),0)
    assert err.value.code==422
    with pytest.raises(ServiceError) as err:await e.infer("digit-cnn","torch-fp32",np.zeros(783))
    assert err.value.code==422
    with pytest.raises(ServiceError) as err:await e.cancel("missing")
    assert err.value.code==404
    await e.close();await reg.close()

@pytest.mark.asyncio
async def test_path_escape_rejected(tmp_path):
    m=tmp_path/"models";m.mkdir()
    (tmp_path/"outside.pt").write_bytes(b"x")
    (m/"manifest.json").write_text(json.dumps([{"id":"digit-cnn","version":"x","runtime":"pytorch","artifact":"../outside.pt","sha256":"0"*64}]))
    reg=Registry(m,tmp_path/"test.db")
    with pytest.raises(ServiceError) as e:await reg.register("digit-cnn","x")
    assert e.value.code==400;await reg.close()
