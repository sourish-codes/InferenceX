"""Optional real-device checks plus CPU-safe API regressions."""
import asyncio,json
from pathlib import Path
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from inferencex.api import create_app
from inferencex.artifacts import ROOT,mnist
from inferencex.runtime import checked_device,TorchRuntime
from inferencex.registry import Registry,ServiceError
from inferencex.engine import Engine

def test_explicit_device_no_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="unavailable"):
        checked_device("cuda:0")
    assert checked_device("cpu").type=="cpu"
    with pytest.raises(ValueError):checked_device("cuda:9")

def test_typed_payload_validation(tmp_path):
    with TestClient(create_app(data_dir=tmp_path)) as c:
        token=json.loads((tmp_path/"tokens.json").read_text())["infer"]
        h={"Authorization":"Bearer "+token}
        for body in [{"version":"torch-fp32"},{"version":"torch-fp32","text":"hello","pixels":[0]*784},{"version":"torch-fp32","text":"hello"}]:
            r=c.post("/v1/models/digit-cnn/infer",json=body,headers=h)
            assert r.status_code==422,r.text

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA runtime unavailable")
def test_gpu_digit_actual_parity():
    x,_=mnist(False);x=x[:32]
    cpu=TorchRuntime(ROOT/"models"/"digit-cnn.pt")
    gpu=TorchRuntime(ROOT/"models"/"digit-cnn.pt","cuda:0")
    assert next(gpu.model.parameters()).is_cuda
    y=cpu.infer_batch(x);z=gpu.infer_batch(x)
    assert np.allclose(y,z,atol=2e-4,rtol=2e-4)
    assert np.array_equal(y.argmax(1),z.argmax(1))

@pytest.mark.asyncio
async def test_optional_families(tmp_path):
    import importlib.util
    reg=Registry(ROOT/"models",tmp_path/"registry.sqlite")
    models=[m for m in reg.allowed.values() if m.get("task")!="mnist" and (m["device"]=="cpu" or torch.cuda.is_available())]
    if not models or not importlib.util.find_spec("torchvision"):
        await reg.close();pytest.skip("Optional model pack unavailable")
    import base64,io
    from PIL import Image
    f=io.BytesIO();Image.new("RGB",(256,256),(120,130,140)).save(f,format="JPEG")
    jpg=base64.b64encode(f.getvalue()).decode()
    e=Engine(reg,max_batch=4,max_wait_ms=12);await e.start()
    try:
        for m in models:
            key=(m["id"],m["version"])
            await reg.register(*key);await reg.load(*key)
            payload={"text":"This film was absolutely wonderful."} if m["task"]=="sentiment" else {"image":jpg}
            result=await asyncio.gather(*(e.infer(*key,payload,10000) for _ in range(2)))
            assert all(x["device"]==m["device"] and x["task"]==m["task"] for x in result)
            for r in result:
                if m["task"]=="object-detection":assert isinstance(r["output"]["detections"],list)
                else:assert 0<=r["output"]["confidence"]<=1 and r["output"]["label"]
            if m["task"]=="sentiment":
                assert all(r["output"]["label"]=="POSITIVE" for r in result)
            with pytest.raises(ServiceError) as exc:await e.infer(*key,{"image":"invalid","text":""},10000)
            assert exc.value.code==422
            await reg.unload(*key)
        assert all(m["leases"]==0 for m in await reg.list())
    finally:
        await e.close();await reg.close()

def test_local_api_reference(tmp_path):
    with TestClient(create_app(data_dir=tmp_path)) as c:
        r=c.get("/docs")
        assert r.status_code==200
        assert "Build with" in r.text and "cdn.jsdelivr.net" not in r.text
        assert "connect-src 'self'" in r.headers["content-security-policy"]
        spec=c.get("/openapi.json").json()
        assert "/v1/models/{mid}/infer" in spec["paths"] and "/docs" not in spec["paths"]


def test_directml_actual_parity():
    import onnxruntime as ort
    from inferencex.runtime import OnnxRuntime
    if "DmlExecutionProvider" not in ort.get_available_providers():pytest.skip("DirectML GPU unavailable")
    x,_=mnist(False);x=x[:16]
    path=ROOT/"models"/"digit-cnn-dynamic.onnx"
    cpu=OnnxRuntime(path);gpu=OnnxRuntime(path,"dml:0")
    assert gpu.session.get_providers()[0]=="DmlExecutionProvider"
    assert np.allclose(cpu.infer_batch(x),gpu.infer_batch(x),atol=1e-4,rtol=1e-4)
    gpu.close();cpu.close()


def test_bounded_image_format_and_mode():
    Image=pytest.importorskip("PIL.Image")
    from inferencex.families import decode_image
    import base64,io
    def encoded(im,fmt,**kwargs):
        stream=io.BytesIO();im.save(stream,format=fmt,**kwargs)
        return base64.b64encode(stream.getvalue()).decode()
    rgb=Image.new("RGB",(16,16),(120,130,140))
    assert decode_image(encoded(rgb,"JPEG")).mode=="RGB"
    with pytest.raises(ValueError):decode_image(encoded(rgb,"TIFF"))
    with pytest.raises(ValueError):decode_image(encoded(Image.new("I;16",(16,16)),"PNG"))
    with pytest.raises(ValueError):decode_image(encoded(rgb,"PNG",save_all=True,append_images=[Image.new("RGB",(16,16),(0,0,0))],duration=50,loop=0))
