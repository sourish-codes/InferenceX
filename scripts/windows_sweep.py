import asyncio,json,time,platform
from pathlib import Path
import torch
from inferencex.benchmark import run_benchmark,csv_text
from inferencex.artifacts import ROOT
async def main():
    torch.set_num_threads(2)
    results=[]
    for version,batch,c in [("torch-fp32",1,10),("torch-fp32",8,10),("onnx-fp32",1,10),("onnx-fp32",8,10),("onnx-int8",8,10),("onnx-fp32",8,50)]:
        for repetition in range(1,4):
            report=await run_benchmark(ROOT,version,c,batch,2,0.5)
            name=f"{version}-b{batch}-c{c}-r{repetition}"
            (ROOT/"benchmarks"/(name+".json")).write_text(json.dumps(report),encoding="utf-8")
            (ROOT/"benchmarks"/(name+".csv")).write_text(csv_text(report),encoding="utf-8")
            summary={k:v for k,v in report.items() if k!="raw"};summary["name"]=name;summary["repetition"]=repetition;results.append(summary)
            print(name,round(report["throughput"],2),round(report["client_ms"].get("p95",0),2),report["success"],report["failed"],flush=True)
    (ROOT/"benchmarks"/"windows-sweep-summary.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
if __name__=="__main__":asyncio.run(main())
