"""Reproducible local data/model preparation; use approved MNIST mirror only."""
from pathlib import Path
import argparse,hashlib,os,sys
from urllib.request import urlopen,Request
import numpy as np
import torch
from torch import nn
from inferencex.runtime import DigitCNN
from inferencex.artifacts import ROOT,CHECKSUMS,mnist,manifest,optimize
def prepare(epochs=3,train_limit=60000):
    (ROOT/"data").mkdir(exist_ok=True);(ROOT/"models").mkdir(exist_ok=True);(ROOT/"benchmarks").mkdir(exist_ok=True)
    for name,expected in CHECKSUMS.items():
        p=ROOT/"data"/name
        if p.is_file() and p.stat().st_size<=16*1024*1024 and hashlib.md5(p.read_bytes(),usedforsecurity=False).hexdigest()==expected:continue
        url="https://storage.googleapis.com/cvdf-datasets/mnist/"+name
        with urlopen(Request(url,headers={"User-Agent":"InferenceX/0.1"}),timeout=30) as res:blob=res.read(16*1024*1024+1)
        if len(blob)>16*1024*1024 or hashlib.md5(blob,usedforsecurity=False).hexdigest()!=expected:raise RuntimeError("Dataset checksum mismatch")
        p.write_bytes(blob)
    dest=ROOT/"models"/"digit-cnn.pt"
    if not dest.exists():
        torch.manual_seed(2026);torch.set_num_threads(2)
        x,y=mnist(True);idx=np.random.default_rng(2026).choice(len(y),min(train_limit,len(y)),replace=False)
        ds=torch.utils.data.TensorDataset(torch.from_numpy(x[idx]),torch.from_numpy(y[idx].astype(np.int64)))
        loader=torch.utils.data.DataLoader(ds,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(2026))
        model=DigitCNN();opt=torch.optim.Adam(model.parameters(),lr=.001);loss=nn.CrossEntropyLoss()
        for epoch in range(epochs):
            model.train()
            for a,b in loader:opt.zero_grad();l=loss(model(a),b);l.backward();opt.step()
            print("trained epoch",epoch+1,flush=True)
        torch.save(model.state_dict(),dest)
    manifest()
    if not (ROOT/"models"/"digit-cnn-dynamic-int8.onnx").is_file():optimize()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--epochs",type=int,default=3);p.add_argument("--train-limit",type=int,default=60000);a=p.parse_args();prepare(a.epochs,a.train_limit)
