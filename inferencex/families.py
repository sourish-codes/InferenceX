"""Trusted pretrained image/text families; strict device selection and bounded preprocessing."""
from __future__ import annotations
import base64,binascii,io
from pathlib import Path
import numpy as np
import torch
from .runtime import checked_device

def decode_image(value):
    from PIL import Image,ImageOps,UnidentifiedImageError
    if not isinstance(value,str) or len(value)>120000: raise ValueError("Expected base64-encoded image")
    try:
        raw=base64.b64decode(value,validate=True)
        if len(raw)>90000:raise ValueError("Compressed image is too large")
        with Image.open(io.BytesIO(raw),formats=["JPEG","PNG","WEBP"]) as im:
            if im.width>2048 or im.height>2048 or im.width<1 or im.height<1:
                raise ValueError("Image dimensions outside 1..2048")
            # Single-frame 8-bit input only: reject integer/float modes and animated images.
            # Never evaluate ImageMath expressions on user-supplied pixels.
            if im.mode not in {"1","L","LA","P","RGB","RGBA","CMYK","YCbCr"} or getattr(im,"n_frames",1)!=1:
                raise ValueError("Only single-frame 8-bit images are accepted")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (binascii.Error,UnidentifiedImageError,OSError,Image.DecompressionBombError) as e:
        raise ValueError("Invalid or unsupported image") from e

def classify_output(logits,labels):
    arr=np.asarray(logits,dtype=np.float32)
    if arr.ndim!=2 or arr.shape[1]!=len(labels) or not np.isfinite(arr).all():
        raise ValueError("Classifier output contract violation")
    p=np.exp(arr-arr.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    results=[]
    for row in p:
        idx=np.argsort(-row)[:min(5,len(labels))]
        results.append({"class":int(idx[0]),"label":labels[idx[0]],"confidence":float(row[idx[0]]),"top_k":[{"class":int(i),"label":labels[i],"confidence":float(row[i])} for i in idx]})
    return results

class FamilyRuntime:
    def __init__(self,path,meta):
        self.meta=meta;self.task=meta["task"];self.device=checked_device(meta["device"])
        arch=meta["architecture"]
        if arch in {"resnet18","mobilenet_v3_small","ssdlite320_mobilenet_v3_large"}:
            from torchvision import models
            if arch=="resnet18":
                self.model=models.resnet18(weights=None); w=models.ResNet18_Weights.IMAGENET1K_V1
            elif arch=="mobilenet_v3_small":
                self.model=models.mobilenet_v3_small(weights=None); w=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            else:
                from torchvision.models.detection import ssdlite320_mobilenet_v3_large,SSDLite320_MobileNet_V3_Large_Weights
                self.model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=91);w=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
            self.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
            self.labels=w.meta["categories"]
            self.transform=w.transforms()
        elif arch=="distilbert-sst2":
            from transformers import DistilBertConfig,DistilBertForSequenceClassification
            from safetensors.torch import load_file
            from tokenizers import BertWordPieceTokenizer
            self.model=DistilBertForSequenceClassification(DistilBertConfig(num_labels=2))
            self.model.load_state_dict(load_file(str(path),device="cpu"),strict=True)
            vocab=Path(path).parent/meta["sidecars"][0]["artifact"]
            self.tokenizer=BertWordPieceTokenizer(str(vocab),lowercase=True)
            self.tokenizer.enable_truncation(max_length=128);self.tokenizer.enable_padding(length=128,pad_id=0,pad_token="[PAD]")
            self.labels=["NEGATIVE","POSITIVE"]
        else:raise ValueError("Unsupported trusted architecture")
        self.model.to(self.device).eval()
    def prepare(self,payload):
        if self.task=="sentiment":
            value=payload.get("text")
            if not isinstance(value,str) or not value.strip() or len(value)>1000:raise ValueError("Enter 1..1000 characters")
            encoded=self.tokenizer.encode(value)
            return np.asarray([encoded.ids,encoded.attention_mask],dtype=np.int64)
        im=decode_image(payload.get("image"))
        if self.task=="object-detection":
            im=im.resize((320,320))
        return self.transform(im).numpy().astype(np.float32,copy=False)
    def infer_batch(self,x):
        batch=torch.from_numpy(x).to(self.device)
        with torch.inference_mode():
            if self.task=="sentiment":
                return self.model(input_ids=batch[:,0,:],attention_mask=batch[:,1,:]).logits.detach().cpu().numpy()
            if self.task=="object-detection":
                result=self.model(list(batch))
                return [{k:v.detach().cpu().numpy() for k,v in row.items()} for row in result]
            return self.model(batch).detach().cpu().numpy()
    def predict_batch(self,x):
        output=self.infer_batch(x)
        if self.task!="object-detection":return classify_output(output,self.labels)
        result=[]
        for row in output:
            boxes=[]
            for box,label,score in zip(row["boxes"],row["labels"],row["scores"]):
                if not np.isfinite(box).all() or not np.isfinite(score):raise ValueError("Detection output invalid")
                if score<.35:continue
                label=int(label)
                if not 0<=label<len(self.labels):raise ValueError("Detection class outside label set")
                boxes.append({"label":self.labels[label],"class":label,"confidence":float(score),"box":[float(max(0,min(1,v/320))) for v in box]})
                if len(boxes)>=30:break
            result.append({"detections":boxes,"coordinate_space":"normalized resized frame","threshold":.35})
        return result
    def close(self):
        self.model=None