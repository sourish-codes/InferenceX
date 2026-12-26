"""Trusted, versioned digit-model runtime adapters. CPU-first."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn

class DigitCNN(nn.Module):
    """Architecture compatible with the owner's previously trained MNIST weights."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(),nn.Linear(32*7*7,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,10))
    def forward(self, x):
        return self.classifier(self.features(x))

def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def tensor(pixels) -> np.ndarray:
    a=np.asarray(pixels,dtype=np.float32)
    if a.shape==(784,): a=a.reshape(1,28,28)
    elif a.shape==(28,28): a=a.reshape(1,28,28)
    if a.shape!=(1,28,28) or not np.isfinite(a).all() or np.min(a)<0 or np.max(a)>1:
        raise ValueError("Expected 784 finite normalized pixels in [0,1]")
    return np.ascontiguousarray(a)

class TorchRuntime:
    runtime="pytorch"
    def __init__(self,path,device="cpu"):
        self.device=checked_device(device)
        self.model=DigitCNN()
        self.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        self.model.to(self.device).eval()
    def infer_batch(self,x):
        with torch.inference_mode(): return self.model(torch.from_numpy(x).to(self.device)).detach().cpu().numpy()
    def close(self): self.model=None

class OnnxRuntime:
    runtime="onnx"
    def __init__(self,path,device="cpu"):
        import onnxruntime as ort
        import onnx
        graph=onnx.load(str(path),load_external_data=False)
        if any(t.data_location==onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
            raise ValueError("External tensor data is unsupported")
        onnx.checker.check_model(graph)
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        options.inter_op_num_threads=1
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        self.device=device
        if device=="dml:0":
            if "DmlExecutionProvider" not in ort.get_available_providers():raise ValueError("DirectML GPU provider unavailable")
            options.enable_mem_pattern=False
            options.add_session_config_entry("session.disable_cpu_ep_fallback","1")
            self.session=ort.InferenceSession(str(path),sess_options=options,providers=[("DmlExecutionProvider",{"device_id":"0"})])
            self.session.disable_fallback()
            if self.session.get_providers()[0]!="DmlExecutionProvider":raise ValueError("DirectML initialization failed; CPU fallback refused")
        elif device=="cpu":
            self.session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        else:raise ValueError("Unsupported ONNX device")
        i=self.session.get_inputs(); o=self.session.get_outputs()
        if len(i)!=1 or i[0].type!="tensor(float)" or i[0].shape[1:]!=[1,28,28] or isinstance(i[0].shape[0],int) or len(o)!=1:
            raise ValueError("Expected dynamic [N,1,28,28] FP32 input and one output")
        self.input=i[0].name;self.output=o[0].name
    def infer_batch(self,x): return self.session.run([self.output],{self.input:x})[0]
    def close(self): self.session=None

def checked_device(device):
    if device == "cpu": return torch.device("cpu")
    if device == "cuda:0" and torch.cuda.is_available():
        return torch.device(device)
    raise ValueError("Requested device is unavailable; no silent fallback")

def load_runtime(runtime,path,meta=None):
    meta=meta or {}
    device=meta.get("device","cpu")
    task=meta.get("task","mnist")
    if task!="mnist":
        if runtime!="pytorch": raise ValueError("Unsupported task runtime")
        from .families import FamilyRuntime
        return FamilyRuntime(path,meta)
    if runtime=="pytorch": return TorchRuntime(path,device)
    if runtime=="onnx" and device in {"cpu","dml:0"}: return OnnxRuntime(path,device)
    raise ValueError("Unsupported runtime/device")

def warm_input(meta):
    task=meta.get("task","mnist")
    shape=meta.get("shape",[1,28,28])
    if task=="sentiment":
        a=np.zeros((2,*shape),dtype=np.int64);a[:,0,0]=101;a[:,1,0]=1
        return a
    return np.zeros((2,*shape),np.float32)

def prepare_request(meta,payload,runtime=None):
    task=meta.get("task","mnist")
    if task=="mnist":
        return tensor(payload)
    if not isinstance(payload,dict): raise ValueError("Use a typed input object for this model")
    if runtime is None: raise ValueError("Model not ready")
    return runtime.prepare(payload)

def batch_outputs(runtime,x):
    if hasattr(runtime,"predict_batch"): return runtime.predict_batch(x)
    return predictions(runtime.infer_batch(x))

def directml_available():
    import onnxruntime as ort
    return "DmlExecutionProvider" in ort.get_available_providers()

def device_status():
    if not torch.cuda.is_available():
        base={"gpu_provider":"DirectML / adapter 0" if directml_available() else None,"gpu_utilization":None,"gpu_memory_total":None,"gpu_memory_free":None,"gpu_allocated":None}
        if directml_available():
            # Report device-wide NVIDIA readings only when the CLI confirms one adapter.
            import shutil,subprocess
            try:
                exe=shutil.which("nvidia-smi")
                if exe:
                    raw=subprocess.run([exe,"--query-gpu=name,memory.total,memory.free,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=2,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).stdout.strip().splitlines()
                    if len(raw)==1:
                        name,total,free,util=[v.strip() for v in raw[0].split(",")]
                        base.update(gpu_provider="DirectML / "+name,gpu_memory_total=int(total)*1024**2,gpu_memory_free=int(free)*1024**2,gpu_utilization=int(util))
            except (ValueError,OSError,subprocess.SubprocessError):pass
        return base
    try:
        free,total=torch.cuda.mem_get_info(0)
        return {"gpu_provider":"CUDA / "+torch.cuda.get_device_name(0),"gpu_utilization":None,"gpu_memory_total":total,"gpu_memory_free":free,"gpu_allocated":torch.cuda.memory_allocated(0)}
    except RuntimeError:
        return {"gpu_provider":"CUDA detected; memory query failed","gpu_utilization":None,"gpu_memory_total":None,"gpu_memory_free":None,"gpu_allocated":None}


def predictions(logits):
    logits=np.asarray(logits,dtype=np.float32)
    if logits.ndim!=2 or logits.shape[1]!=10 or not np.isfinite(logits).all():raise ValueError("Runtime output contract violation")
    ex=np.exp(logits-np.max(logits,axis=1,keepdims=True)); probs=ex/ex.sum(axis=1,keepdims=True)
    return [{"class":int(np.argmax(p)),"confidence":float(np.max(p)),"probabilities":p.tolist()} for p in probs]
