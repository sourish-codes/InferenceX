"""Opt-in official pretrained artifacts, pinned source revisions. No runtime network fetching."""
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path
import torch
from inferencex.runtime import digest
from inferencex.artifacts import ROOT
def prepare(root:Path,only=None):
    root=Path(root);models=root/"models";manifest=models/"manifest.json"
    torch.hub.set_dir(str(root/".inferencex"/"model-cache"))
    existing=json.loads(manifest.read_text(encoding="utf-8"))
    added=[]
    def add(meta):
        nonlocal existing
        existing=[m for m in existing if (m["id"],m["version"])!=(meta["id"],meta["version"])]
        existing.append(meta)
        tmp=manifest.with_suffix(".tmp");tmp.write_text(json.dumps(existing,indent=2),encoding="utf-8");tmp.replace(manifest)
        added.append(meta["version"])
    def variants(mid,arch,task,path,shape,source,sidecars=None):
        for device,tag in [("cpu","cpu"),("cuda:0","cuda")]:
            m={"id":mid,"architecture":arch,"task":task,"version":mid+"-fp32-"+tag,"runtime":"pytorch","precision":"FP32","artifact":path.name,"sha256":digest(path),"size_bytes":path.stat().st_size,"device":device,"shape":shape,"source":source}
            if sidecars:m["sidecars"]=sidecars
            add(m)
    if only in (None,"digit"):
        orig=next(m for m in existing if m["id"]=="digit-cnn" and m["version"]=="torch-fp32")
        add(dict(orig,version="torch-fp32-cuda",device="cuda:0"))
        onnx=next(m for m in existing if m["id"]=="digit-cnn" and m["version"]=="onnx-fp32")
        add(dict(onnx,version="onnx-fp32-dml",device="dml:0"))
    if only in (None,"vision","mobile","resnet","detection"):
        from torchvision import models as tv
        from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
        specs=[("resnet18","resnet18","image-classification",tv.ResNet18_Weights.IMAGENET1K_V1,[3,224,224]),("mobilenet-v3","mobilenet_v3_small","image-classification",tv.MobileNet_V3_Small_Weights.IMAGENET1K_V1,[3,224,224]),("ssdlite320","ssdlite320_mobilenet_v3_large","object-detection",SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,[3,320,320])]
        for mid,arch,task,weights,shape in specs:
            if only not in (None,"vision") and mid!={"mobile":"mobilenet-v3","resnet":"resnet18","detection":"ssdlite320"}.get(only):continue
            dest=models/(mid+".pt")
            existing_meta=next((m for m in existing if m["id"]==mid and m["device"]=="cpu"),None)
            if existing_meta and dest.is_file() and digest(dest)==existing_meta["sha256"]:
                print("Reuse verified existing",mid,flush=True);continue
            # Official weight URL includes a hash prefix; torchvision verifies it.
            state=weights.get_state_dict(progress=True,check_hash=True)
            tmp=dest.with_suffix(".tmp");torch.save(state,tmp);tmp.replace(dest)
            variants(mid,arch,task,dest,shape,weights.url)
    if only in (None,"text"):
        from huggingface_hub import HfApi,hf_hub_download
        repo="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        revision=HfApi().model_info(repo).sha
        path=models/"distilbert-sst2.safetensors";vocab=models/"distilbert-vocab.txt"
        for name,dest in (("model.safetensors",path),("vocab.txt",vocab)):
            tmp=dest.with_suffix(".tmp");shutil.copy2(hf_hub_download(repo,name,revision=revision),tmp);tmp.replace(dest)
        variants("distilbert-sst2","distilbert-sst2","sentiment",path,[2,128],repo+"@"+revision,[{"artifact":vocab.name,"sha256":digest(vocab)}])
    print("Prepared approved versions:",", ".join(added))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--only",choices=["digit","vision","mobile","resnet","detection","text"]);a=p.parse_args();prepare(a.root,a.only)