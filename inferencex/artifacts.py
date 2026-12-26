"""Create independent dynamic-batch ONNX artifacts and evaluate held-out MNIST."""
from __future__ import annotations
import argparse,gzip,hashlib,json,struct,time
from pathlib import Path
import numpy as np
import torch
from .runtime import TorchRuntime,OnnxRuntime,digest

ROOT=Path(__file__).resolve().parents[1]
CHECKSUMS={"train-images-idx3-ubyte.gz":"f68b3c2dcbeaaa9fbdd348bbdeb94873","train-labels-idx1-ubyte.gz":"d53e105ee54ea40749a09fcbcd1e9432","t10k-images-idx3-ubyte.gz":"9fb629c4189551a2d022fa330f9573f3","t10k-labels-idx1-ubyte.gz":"ec29112dd5afa0611ce80d1b7f02629c"}
def mnist(train=False,root=ROOT):
    prefix="train" if train else "t10k";n=60000 if train else 10000
    def read(name,magic):
        p=root/"data"/name
        if p.stat().st_size>16*1024*1024:raise ValueError("Dataset exceeds cap")
        blob=p.read_bytes()
        if hashlib.md5(blob,usedforsecurity=False).hexdigest()!=CHECKSUMS[name]:raise ValueError("Dataset checksum mismatch")
        import io
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as f:raw=f.read(48*1024*1024+1)
        offset=16 if magic==2051 else 8
        if struct.unpack(">II",raw[:8])!=(magic,n) or len(raw)!=offset+n*(784 if magic==2051 else 1):raise ValueError("Invalid MNIST header")
        if magic==2051 and struct.unpack(">II",raw[8:16])!=(28,28):raise ValueError("Invalid shape")
        return np.frombuffer(raw,np.uint8,offset=offset).copy()
    a=read(prefix+"-images-idx3-ubyte.gz",2051).reshape(n,1,28,28).astype(np.float32)/255
    y=read(prefix+"-labels-idx1-ubyte.gz",2049)
    return a,y

def manifest(root=ROOT):
    m=root/"models"; records=[]
    for version,runtime,precision,file in [("torch-fp32","pytorch","FP32","digit-cnn.pt"),("onnx-fp32","onnx","FP32","digit-cnn-dynamic.onnx"),("onnx-int8","onnx","INT8","digit-cnn-dynamic-int8.onnx")]:
        p=m/file
        if p.is_file():records.append({"id":"digit-cnn","version":version,"runtime":runtime,"precision":precision,"artifact":file,"sha256":digest(p),"size_bytes":p.stat().st_size,"device":"cpu","shape":[1,28,28],"task":"mnist"})
    manifest_path=m/"manifest.json"
    if manifest_path.exists():
        extra=[r for r in json.loads(manifest_path.read_text(encoding="utf-8")) if r.get("id")!="digit-cnn"]
        records.extend(extra)
    manifest_path.write_text(json.dumps(records,indent=2),encoding="utf-8")
    return records

def optimize(root=ROOT):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader,QuantType,QuantFormat,quantize_static
    torch.set_num_threads(2)
    m=root/"models";source=m/"digit-cnn.pt";fp=m/"digit-cnn-dynamic.onnx";quant=m/"digit-cnn-dynamic-int8.onnx"
    rt=TorchRuntime(source)
    # Separate outputs: never overwrite source. Dynamic first axis preserves true batching.
    torch.onnx.export(rt.model,(torch.zeros((1,1,28,28)),),str(fp),input_names=["pixels"],output_names=["logits"],dynamic_axes={"pixels":{0:"batch"},"logits":{0:"batch"}},opset_version=17,dynamo=False)
    onnx.checker.check_model(str(fp))
    train,_=mnist(True,root); x,y=mnist(False,root)
    indices=np.random.default_rng(2026).choice(len(train),256,replace=False)
    class Reader(CalibrationDataReader):
        def __init__(self):self.i=0
        def get_next(self):
            if self.i>=len(indices):return None
            j=int(indices[self.i]);self.i+=1;return {"pixels":train[j:j+1]}
        def rewind(self):self.i=0
    quantize_static(str(fp),str(quant),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=["Conv","Gemm","MatMul"])
    onnx.checker.check_model(str(quant))
    refs=[];results=[]; predictions=[]
    for label,p,runner in [("torch-fp32",source,rt),("onnx-fp32",fp,OnnxRuntime(fp)),("onnx-int8",quant,OnnxRuntime(quant))]:
        for i in range(10):runner.infer_batch(x[i:i+1])
        start=time.perf_counter()
        out=np.concatenate([runner.infer_batch(x[i:i+64]) for i in range(0,len(x),64)])
        elapsed=time.perf_counter()-start
        pred=out.argmax(1)
        if not refs:refs.append(out)
        times=[]
        for i in range(500):
            t=time.perf_counter();runner.infer_batch(x[i:i+1]);times.append((time.perf_counter()-t)*1000)
        result={"version":label,"accuracy":float((pred==y).mean()),"agreement_with_torch":float((pred==refs[0].argmax(1)).mean()),"max_abs_logit_difference":float(np.max(np.abs(out-refs[0]))),"size_bytes":p.stat().st_size,"sha256":digest(p),"warm_batch1_p50_ms":float(np.percentile(times,50)),"warm_batch1_p95_ms":float(np.percentile(times,95)),"batch64_samples_per_second":len(y)/elapsed}
        results.append(result);print(result,flush=True);runner.close()
    report={"scope":"10,000 official held-out MNIST test samples; 256 training-only samples for calibration; CPU 2 intra-op threads; batch-64 quality/throughput, 500 warm batch-1 latency calls; no HTTP overhead","results":results,"torch":torch.__version__}
    (root/"benchmarks"/"optimization.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    manifest(root)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--manifest-only",action="store_true");p.add_argument("--root",type=Path,default=ROOT);args=p.parse_args()
    if args.manifest_only:print(manifest(args.root))
    else:optimize(args.root)
