# InferenceX

**Performance by design.**

![Python 3.14](https://img.shields.io/badge/Python-3.14-36454F) ![TypeScript](https://img.shields.io/badge/TypeScript-React-705E4C) ![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-817A40) ![License MIT](https://img.shields.io/badge/License-MIT-8C503A)

InferenceX is an independently built local AI inference-serving engine. It accepts typed requests, resolves a trusted model version, groups compatible requests into batches, executes through PyTorch or ONNX Runtime, and reports actual outcomes and timings. It is a systems engineering project, not an LLM wrapper or a hosted production service.

A local-first inference engine with a CPU baseline and optional GPU/model pack built by **Sourish** ([sourish-codes](https://github.com/sourish-codes)). The project independently implements version-aware scheduling, bounded dynamic batching, admission/backpressure, deadlines, cancellation, model lifecycle, and measurement. PyTorch/ONNX Runtime perform actual tensor computation, not the scheduling logic.

## What you can do

- Register checksum-approved models and explicitly select an available CPU or GPU version.
- Submit handwritten digits, images or English text with typed input validation.
- Inspect queue admission, dynamic batching, deadlines, cancellation and exact response mapping.
- Compare measured FP32/INT8 size, accuracy, latency and throughput; export benchmark JSON/CSV.
- Inspect request history, resource utilization, model state and a self-contained local OpenAPI reference.

| Approved family | Input | Verified local device |
|---|---|---|
| Digit CNN | 784 normalized pixels | CPU (PyTorch/ONNX), GPU (PyTorch CUDA / ONNX DirectML FP32) |
| ResNet-18 | Image | CPU and CUDA |
| MobileNetV3 Small | Image | CPU and CUDA |
| SSDLite320 | Image | CPU and CUDA |
| DistilBERT SST-2 | English text | CPU and CUDA |

All five approved CUDA model versions passed local HTTP execution on the RTX 3050; the digit CUDA version was also verified through the workspace. DirectML remains a separate verified digit route. Other hardware and arbitrary models are not implied.

## Architecture

```mermaid
flowchart LR
  Client --> Gateway[Typed FastAPI and role checks]
  Gateway --> Registry[Exact model version / SQLite]
  Registry --> Queue[Bounded FIFO + leases]
  Queue --> Batch[Size/time compatible batching]
  Batch --> Worker[Bounded off-loop worker]
  Worker --> Runtime[PyTorch CPU or CUDA / ONNX CPU or DirectML]
  Runtime --> Response[Map outputs / complete futures]
  Queue --> Telemetry[Metrics and structured events]
  Runtime --> Telemetry
```

See [architecture](docs/architecture.md), [scheduling](docs/scheduling.md), [benchmarks](docs/benchmarking.md), [security](SECURITY.md), and [interview guide](docs/interview-guide.md). The React + TypeScript dashboard provides real model management, drawing/held-out-sample playground, optimization, benchmark jobs and export, request monitor, resources, logs and documentation.

## Verified Windows results (26 Dec 2026)

AMD Ryzen 5 7235HS (4 cores / 8 logical), 23.7 GiB RAM; Python 3.14.0, PyTorch CPU 2.16.0, ONNX Runtime 1.32.0. RTX 3050 is present; the historical CPU figures below do not measure GPU performance. See the optional model-pack guide for current device support and verification. The first **18 CPU benchmark trials** (2-second measured and 0.5-second warmup, 3 repeats per condition) processed **121,984 successes / 0 failures**. These are short **direct-engine** tests, not HTTP, GPU, production, or guaranteed service capacity.

| Runtime | Max batch | Clients | Median req/s | Median P95 |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 1 | 10 | 827.29 | 13.87 ms |
| PyTorch FP32 | 8 | 10 | 2,358.00 | 6.58 ms |
| ONNX FP32 | 1 | 10 | 1,754.97 | 6.77 ms |
| ONNX FP32 | 8 | 10 | 5,814.67 | 2.81 ms |
| ONNX INT8 | 8 | 10 | 4,164.23 | 3.89 ms |
| ONNX FP32 | 8 | 50 | 5,386.28 | 11.40 ms |

PyTorch batch-8 throughput improved 2.85×, with lower P95 on this workload. ONNX FP32 at batch 8 was 3.31× the same-runtime batch-1 baseline. INT8 was smaller but slower than ONNX FP32 here. Higher concurrency increased latency. No improvement is promised on other models/machines. [Summary data](benchmarks/windows-sweep-summary.json); local raw JSON/CSV reports are retained, reproducible with `scripts/windows_sweep.py`.

| Model | Held-out MNIST accuracy | Artifact | Warm batch-1 p95 |
|---|---:|---:|---:|
| PyTorch FP32 | 98.29% | 427,305 B | 0.415 ms |
| ONNX FP32 | 98.29% | 425,564 B | 0.063 ms |
| ONNX INT8 QDQ | 98.11% | 117,856 B | 0.176 ms |

10,000 official held-out test examples; 256 calibration examples drawn only from training data (seed 2026); 2 CPU threads. FP32 output max absolute logit difference 5.72e-6. INT8 reduces size **72.4%** relative to original PyTorch artifact at 0.18 percentage point accuracy loss. Latency above is warm direct runtime, not HTTP or scheduling. [Optimization evidence](benchmarks/optimization.json). Legacy ONNX exporter chosen to verify dynamic batch axes; exporter deprecation is documented.

## Quick start (CPU baseline)

Windows PowerShell (Python 3.14, Node 24). For a fresh checkout:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts/prepare_models.py
cd frontend
npm ci
npm run build
cd ..
.\.venv\Scripts\python.exe -m inferencex.api --port 8008
```

Open http://127.0.0.1:8008/ for the workspace. API docs at `/docs`.

Linux/macOS shell (CPU wheel availability depends on platform; use the official PyTorch install instructions on macOS):

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu  # Linux x86_64
python -m pip install -r requirements-dev.txt
PYTHONPATH=. python scripts/prepare_models.py
npm ci --prefix frontend
npm run build --prefix frontend
python -m inferencex.api --port 8008
```

For the independently installable image/detection/sentiment pack and verified Windows DirectML route, follow [the optional model setup](docs/multi-model.md). Models, data, runtime state and tokens excluded from Git. The preparation script uses a fixed approved MNIST mirror and verifies reference file checksums; trains architecture from scratch if weights absent, then exports FP32 and calibrated INT8. Fresh training scores vary; the reported Windows results are for the owner's existing VisionEdge-trained weights, not a promise for new training. Source data attribution: Yann LeCun, Corinna Cortes, Christopher J.C. Burges, [MNIST mirror](https://github.com/cvdfoundation/mnist). Artifacts/datasets remain local; verify separate distribution terms before redistribution. The software does not need other projects at runtime.

### API

```python
import json, pathlib, httpx
token = json.loads(pathlib.Path(".inferencex/tokens.json").read_text())["infer"]
headers = {"Authorization": f"Bearer {token}"}
base = "http://127.0.0.1:8008"
sample=httpx.get(base+"/v1/sample?index=0",headers=headers).json()
result=httpx.post(base+"/v1/models/digit-cnn/infer",headers=headers,json={"version":"torch-fp32","pixels":sample["pixels"],"timeout_ms":5000})
print(result.json())
```

Admin token for lifecycle/monitoring/jobs. Trusted local browser uses a same-origin HttpOnly session; do not publicly expose. Disable the convenience UI session with `--no-local-ui` for API-only testing. Tokens generated into ignored local state, or set environment variables. API validates exact version and normalized 784 pixels. Outputs include probabilities, predicted class, queue/execution/total ms, batch ID and actual batch size.

### Reproducible benchmarking

```powershell
.\.venv\Scripts\python.exe -m inferencex.benchmark --version torch-fp32 --batch 1 --concurrency 10 --duration 3 --output benchmarks/b1.json
.\.venv\Scripts\python.exe -m inferencex.benchmark --version torch-fp32 --batch 8 --concurrency 10 --duration 3 --output benchmarks/b8.json
.\.venv\Scripts\python.exe -m coverage run -m pytest -q
.\.venv\Scripts\python.exe -m coverage report -m
```

The browser benchmark creates a fresh isolated registry/runtime and separate scheduler; reports can be exported JSON/CSV. Direct engine client latency excludes HTTP encoding. Actual request monitor shows HTTP-serving engine work only; benchmark jobs do not inflate live serving metrics.

## Deployment and safety

Dockerfile/Compose use a CPU runtime with a non-root container, local host-only port publication, read-only model/data mounts, metadata volume, healthcheck and graceful stop timeout. See [deployment](docs/deployment.md). GitHub Actions CI is configured and passing on the main branch. Local tests and type-check/build evidence are documented in [verification](docs/verification.md). The release audit found no known vulnerabilities in the audited base Python and npm dependencies; the optional image dependency has a documented upstream advisory with application-level input restrictions. See [SECURITY.md](SECURITY.md) and [release readiness](docs/release-readiness.md). Third-party model/data terms are separate from the MIT code license.

**Limitations:** single-process engine, one scheduler worker, a fixed approved model catalog, no arbitrary model uploads, distributed workers, priority scheduling, adaptive/continuous batching or LLM KV cache. CPU digit inference, CPU image classification, object detection, English sentiment classification and DirectML GPU digit inference are verified. PyTorch CUDA execution is separately verified across the five approved model families; GPU Docker and CUDA CI are not claimed. No audited production isolation, multi-tenant auth or public deployment. Timeouts do not preempt already executing native calls. The local session grants admin on trusted localhost; no public exposure. Benchmarks were measured on one laptop, not production capacity. No simulated performance figures, paid APIs or model downloads at startup.

HTTP smoke: 200/200 requests succeeded with 238.19 req/s and P95 70.84 ms (see benchmarks/windows-http-smoke.json). Initial CPU Docker non-root container readiness and real prediction verified. Historical core scheduler branch coverage 90%, registry 87%, runtime 92%; whole package 79% at the initial CPU milestone. Final optional-model regression and preparation tests are listed in [verification](docs/verification.md). Remote GitHub CI successfully passed on the main branch.

License: MIT for original code only; separate model/data terms apply.

Author: Sourish Saha • GitHub: sourish-codes.

## Optional CUDA and multi-model pack

The CPU baseline remains the default dependency set. The optional model pack adds CPU pretrained ResNet-18/MobileNetV3 image classification, SSDLite320 object detection and DistilBERT sentiment analysis, plus explicit optional PyTorch CUDA versions and the verified Windows DirectML route; see [setup, limits and verification](docs/multi-model.md). GPU execution must be verified on the target hardware; no silent CPU fallback is permitted.

### Verified GPU route

DirectML ONNX FP32 runs on the RTX 3050 with strict no-CPU-fallback configuration. GPU/CPU parity: 64 held-out digits, 100% class agreement and 56 profiled GPU nodes, zero CPU nodes. Three paired local direct-engine trials: CPU 5937.51 req/s (2.77 ms P95), DirectML 1620.29 req/s (9.40 ms P95). This small model is CPU-faster, not a GPU speedup claim. [Parity](benchmarks/windows-directml-parity.json) · [Device comparison](benchmarks/windows-device-comparison.json). See the paired CUDA benchmark below; the CPU/DirectML comparison and CPU/CUDA comparison are separate experiments.

### Verified additional models

- [MobileNetV3 Small](benchmarks/windows-mobilenet-smoke.json): Pembroke, 86.02% confidence on the official TorchVision dog sample.
- [ResNet-18](benchmarks/windows-resnet-smoke.json): Pembroke, 42.88% confidence, 50.78 ms direct execution on the same sample.
- [SSDLite320](benchmarks/windows-object-smoke.json): dog, 94.10% confidence with normalized bounding box.

- [DistilBERT SST-2](benchmarks/windows-sentiment-smoke.json): positive and negative example sentences both correctly classified via the live local CPU API (99.988% and 99.974% model confidence, respectively).

These are illustrative CPU smoke tests, not dataset-level accuracy or speed comparisons. All five approved model families were verified through the live API. CPU/DirectML regression: 26 passed, one CUDA-only skip (rechecked 28 Dec). CUDA regression: 26 passed, one DirectML-only skip; frontend production build passed. A clean-source CPU rehearsal and a fresh non-root Docker smoke also passed. See [release readiness](docs/release-readiness.md).

### Verified NVIDIA CUDA (28 Dec 2026)

RTX 3050 6 GB Laptop GPU, driver 591.66, PyTorch 2.14.1+cu130, CUDA runtime 13.0, Python 3.14; separate `.venv-gpu` environment. The three paired 3-second PyTorch digit-CNN trials used the same FP32 artifact, fixed first 256 held-out MNIST inputs, 1-second warmup, 10 clients, batch cap 8, 5 ms flush, two Torch CPU threads, and one scheduler worker.

| Metric | PyTorch CPU | PyTorch CUDA |
|---|---:|---:|
| Median throughput | 2,371.73 req/s | 3,905.50 req/s |
| Median client P95 | 6.98 ms | 4.27 ms |
| Successful requests | 24,284 | 34,886 |
| Failed requests | 0 | 0 |

CUDA measured 1.65x median throughput and 38.8% lower median P95 on this particular direct-engine workload. This excludes HTTP and is not a universal GPU-speedup or production-capacity claim. [Six sanitized trials](benchmarks/windows-cuda-paired.json), [live CUDA API and workspace evidence](benchmarks/windows-cuda-http-smoke.json), [reproduction and setup](docs/multi-model.md). The full six original reports remain local; their hashes, configuration and aggregate metrics are in the public summary.
