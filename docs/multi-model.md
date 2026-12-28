# Optional model families and GPU serving

This extension adds typed task inputs and explicit per-version device routing through the existing bounded scheduler, model leases, request history, metrics and benchmark pipeline. The existing CPU digit/ONNX baseline remains independent.

## Install the verified CPU model families (Windows)

Complete the CPU baseline quick start first. From the repository root, install the pinned optional dependencies into that project's virtual environment. The matching CPU TorchVision wheel is separate from the ordinary package index.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-families.txt
.\.venv\Scripts\python.exe -m pip install --no-deps torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m inferencex.prepare_families
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m inferencex.api --port 8008
```

Preparation is opt-in and downloads weights from the official sources. The DistilBERT model and vocabulary are pinned to revision `714eb0fa89d2f80546fda750413ed43d93601a13` and have fixed SHA-256 expectations. Reruns reuse checksum-matching local weights. For a single family, use `--only digit`, `--only mobile`, `--only resnet`, `--only detection`, or `--only text`. The model store and local data are excluded from Git; no other workspace is required. The optional packages and matching versions are those exercised locally; the install instructions specify a reproducible equivalent environment, not a promise that every operating system offers the same wheels.

## Verified optional NVIDIA CUDA environment (Windows)

Use a separate virtual environment. Verified on the RTX 3050 6 GB laptop GPU, NVIDIA driver 591.66, Python 3.14.0, PyTorch 2.14.1+cu130 and TorchVision 0.29.1+cu130. `torch.version.cuda` reports 13.0; availability and an actual CUDA tensor operation/engine inference must pass before relying on it. Do not change `.venv`.

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-dev.txt -r requirements-families.txt
.\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.rand(8,device='cuda').sum().item())"
.\.venv-gpu\Scripts\python.exe -m inferencex.prepare_families
.\.venv-gpu\Scripts\python.exe -m pytest -q
.\.venv-gpu\Scripts\python.exe -m inferencex.api --port 8008
```

Stop an existing InferenceX server on that port normally before starting the new runtime. The model store remains private and is ignored in Git. The explicit preparation script obtains official Torchvision weights with source checksum validation, and a pinned Hugging Face DistilBERT revision using safetensors and a local hashed vocabulary. Runtime loading uses only approved hashed local artifacts; it does not fetch arbitrary model URLs or execute remote model code.

## Exact model/task routes

| Task | Model | Input | Output |
|---|---|---|---|
| Digit classification | digit-cnn | 784 normalized pixels | Digit, probability distribution |
| Image classification | resnet18 / mobilenet-v3 | Base64 compressed JPEG/PNG/WebP | ImageNet label, top five probabilities |
| Object detection | ssdlite320 | Base64 compressed image | COCO labels, scores, normalized boxes (resized frame) |
| English sentiment | distilbert-sst2 | 1–1000 characters | POSITIVE/NEGATIVE probabilities |

CPU and CUDA model versions are distinct. CUDA requests fail explicitly if CUDA is unavailable. No model fallback occurs; model loading remains capped at three simultaneous registered-ready/loading/draining runtime instances. Input decoding and preprocessing are bounded by image byte and dimension limits, fixed image sizes, and fixed 128-token text sequences. The historical ONNX FP32/INT8 CPU variants remain distinct from the verified DirectML ONNX FP32 digit route. This is not a production endpoint or an LLM text-generation platform.

Use `/v1/models/{id}/infer` with the exact version and exactly one of `pixels`, `image`, or `text`. Register/load authorized manifest versions before inference. `/v1/system/resources` provides measured CUDA device-wide memory and PyTorch process allocation when available.

Benchmarks accept `model_id` and `version`, with fixed MNIST held-out inputs or explicitly labeled synthetic images and example text. Synthetic throughput is not model quality. Do not claim GPU acceleration or model-family correctness until the target device smoke, CPU regressions and optional family tests pass. Object detection boxes use normalized resized-frame coordinates. Sentiment is an English text classifier, not an inference about a person's internal feelings.

## Sources
- PyTorch official CUDA install index: https://download.pytorch.org/whl/cu130
- Torchvision model weights: https://docs.pytorch.org/vision/stable/models.html
- DistilBERT model card: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english

## Verified Windows DirectML GPU serving

The Windows DirectML execution provider is an additional real GPU route for the MNIST ONNX FP32 artifact, independent of optional NVIDIA CUDA Torch. Install `onnxruntime-directml==1.24.4` in an isolated target folder and set process-local `PYTHONPATH` before starting InferenceX. Do not mix two ONNX Runtime wheels in the original environment.

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target .inferencex/dml-packages onnxruntime-directml==1.24.4
$env:PYTHONPATH="$(Get-Location);$((Resolve-Path .inferencex/dml-packages).Path)"
.\.venv\Scripts\python.exe -m inferencex.prepare_families --only digit
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m inferencex.api --port 8008
```

Version `onnx-fp32-dml` selects adapter 0 explicitly, disables ONNX CPU EP fallback and runtime fallback. On the owner's sole Windows NVIDIA RTX 3050 adapter the profile contained 56 DirectML kernel events and zero CPU events across 64 held-out MNIST examples; CPU/GPU class agreement was 100%, maximum absolute logit difference 2.86e-6. Paired benchmark median throughput and P95: ONNX CPU 5937.51 req/s / 2.77 ms; DirectML 1620.29 req/s / 9.40 ms (three 2-second direct-engine trials, batch cap 8, concurrency 10; no failed requests). This small CNN is faster on CPU; GPU dispatch overhead matters. See benchmark JSONs.

Source: [ONNX Runtime DirectML provider](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). CUDA Torch is verified in the separate GPU environment on the RTX 3050; DirectML remains independently verified. The verified SSDLite320 COCO V1 artifact and compatible TorchVision libraries were reused from the owner's existing local project and independently checked in this project; CPU object-detection tests passed. MobileNetV3 Small and ResNet-18 official weights were checksum-verified and independently executed locally on CPU (see the tracked smoke reports). The official pinned DistilBERT model and vocabulary were SHA-256 verified and installed; positive and negative sentence predictions passed both isolated-engine and live HTTP checks. All five model families were exercised locally. The earlier CPU/DirectML suite passed 26 tests with one CUDA-only skip. The CUDA suite independently passed 26 with one DirectML-only skip. See [SECURITY.md](../SECURITY.md) for the documented upstream Pillow advisory and the strict image-input safeguards.

### Reproduce the paired CUDA comparison

Run both versions from the **same** `.venv-gpu`, keeping the approved digit artifact and configuration constant. Stop other heavy work and use a fresh report directory if you are preserving previous measurements.

```powershell
New-Item -ItemType Directory -Force .inferencex/repeat | Out-Null
foreach ($i in 1..3) {
  $suffix = if ($i -eq 1) { '' } else { "-$i" }
  .\.venv-gpu\Scripts\python.exe -m inferencex.benchmark --version torch-fp32 --batch 8 --concurrency 10 --duration 3 --warmup 1 --output ".inferencex/repeat/cpu-benchmark$suffix.json"
  .\.venv-gpu\Scripts\python.exe -m inferencex.benchmark --version torch-fp32-cuda --batch 8 --concurrency 10 --duration 3 --warmup 1 --output ".inferencex/repeat/cuda-benchmark$suffix.json"
}
.\.venv-gpu\Scripts\python.exe scripts/summarize_cuda_benchmarks.py --input .inferencex/repeat --output .inferencex/repeat/summary.json
```

Published measured aggregates: [paired trials](../benchmarks/windows-cuda-paired.json). Inputs and raw samples remain local, with SHA-256 digests of each source report for traceability. Benchmark performance is sensitive to device, model, batching and contention.

### Verified CUDA routes

On 28 Dec, HTTP responses for `torch-fp32-cuda`, `mobilenet-v3-fp32-cuda`, `resnet18-fp32-cuda`, `ssdlite320-fp32-cuda`, and `distilbert-sst2-fp32-cuda` explicitly reported `cuda:0`; the workspace selected the actual CUDA digit version and correctly predicted held-out digit 7. Both sentiment examples returned the expected labels; the image smoke tests verify execution, not correctness across breeds or datasets. [Sanitized evidence](../benchmarks/windows-cuda-http-smoke.json).
