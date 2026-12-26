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
    def __init__(self,path):
        self.model=DigitCNN()
        self.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        self.model.eval()
    def infer_batch(self,x):
        with torch.inference_mode(): return self.model(torch.from_numpy(x)).numpy()
    def close(self): self.model=None

class OnnxRuntime:
    runtime="onnx"
    def __init__(self,path):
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
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        i=self.session.get_inputs(); o=self.session.get_outputs()
        if len(i)!=1 or i[0].type!="tensor(float)" or i[0].shape[1:]!=[1,28,28] or isinstance(i[0].shape[0],int) or len(o)!=1:
            raise ValueError("Expected dynamic [N,1,28,28] FP32 input and one output")
        self.input=i[0].name;self.output=o[0].name
    def infer_batch(self,x): return self.session.run([self.output],{self.input:x})[0]
    def close(self): self.session=None

def load_runtime(runtime,path):
    if runtime=="pytorch": return TorchRuntime(path)
    if runtime=="onnx": return OnnxRuntime(path)
    raise ValueError("Unsupported runtime")

def predictions(logits):
    logits=np.asarray(logits,dtype=np.float32)
    if logits.ndim!=2 or logits.shape[1]!=10 or not np.isfinite(logits).all():raise ValueError("Runtime output contract violation")
    ex=np.exp(logits-np.max(logits,axis=1,keepdims=True)); probs=ex/ex.sum(axis=1,keepdims=True)
    return [{"class":int(np.argmax(p)),"confidence":float(np.max(p)),"probabilities":p.tolist()} for p in probs]
