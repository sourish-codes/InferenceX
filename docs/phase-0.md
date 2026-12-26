# InferenceX — Phase 0 architecture and release plan
Date: 26 December 2026. Owner: Sourish Saha. This is a proposed design, not a functional release.

## Decisions and scope
InferenceX is a local AI serving engine with its own bounded version-aware scheduler, dynamic batching, model registry/lifecycle, request telemetry and benchmarking. VisionEdge demonstrates vision capabilities; CloudForge manages infrastructure workloads; NeuroSearch demonstrates retrieval; Quorix demonstrates consensus. InferenceX serves model computations reliably. No changes to those repositories.

## Laptop assessment (observed)
- Windows 11 Home Single Language; AMD Ryzen 5 7235HS, 4 physical cores / 8 logical processors.
- RAM 23.7 GiB, free RAM 14.0 GiB at inspection. Free C: storage 84.8 GiB.
- NVIDIA RTX 3050 Laptop GPU, 6144 MiB VRAM; driver 591.66. GPU inference/provider support not verified.
- Python 3.14.0; Node 24.14.1, npm 11.11.0, Git 2.55.0, Docker CLI 29.10.2. Docker daemon state and clean install not yet verified.
- VisionEdge's existing isolated virtual environment reports Python 3.14.0, Torch CPU 2.16.0, ONNX 1.24.0, ONNX Runtime 1.32.0, NumPy 2.5.5. Relevant existing trusted artifacts: digit-cnn.pt (427305 bytes), digit-cnn-fp32.onnx (438816 bytes), digit-cnn-int8.onnx (128311 bytes). Inspect trust/architecture/license and representative held-out data before copying; do not modify existing files or require other projects at runtime.
- Python 3.11/3.12 preferred in supplied guide for compatibility; choose a verified Python version based on current wheel availability. Since local existing PyTorch CPU/ONNX adapters report 3.14, test dependency resolution in a fresh separate environment; pin proven versions. Use no mandatory paid services. No arbitrary remote model downloads; follow approved source and license policy.

## Architecture / request lifecycle
```mermaid
flowchart LR
  C[Client / dashboard] --> A[FastAPI gateway: auth, typed validation, size limits]
  A --> R[Resolve exact model ID and version]
  R --> S[Global bounded FIFO scheduler: caps, deadlines, cancellation]
  S --> B[Compatible keyed queues: size/time flush]
  B --> W[Bounded off-event-loop executor]
  W --> P[PyTorch CPU or ONNX CPU]
  P --> O[Postprocess / response mapping]
  O --> C
  R <--> D[(SQLite registry)]
  W <--> L[Model lease and lifecycle lock]
  S --> M[Low-cardinality metrics + safe logs]
  B --> M
  W --> M
  O --> M
  M --> H[(Bounded history / benchmark results)]
```
Single Uvicorn process initially. Runtime adapters separate from API, scheduler and model-specific pre/postprocessing. Use one bounded worker initially, runtime thread count measured instead of oversubscribing CPU. Model records key=(id,version); reject fallback to another version/precision. Treat native inference as non-preemptible: cancelled/deadline HTTP responder resolves once, underlying execution retains lease and semaphore until return. Registry metadata persists; runtime readiness resets on restart. Use per-model asynchronous lifecycle locks, active lease refs, draining admission gate, explicit failure cleanup. Trusted local artifacts only within dedicated root; hash and verify manifest before load, reject symlinks/escape and unsafe pickle. Prefer safetensors or known trusted weights_only model; ONNX validated against manifest, bounded graph/input shapes, no arbitrary Python code. Model license and data provenance recorded separately.

### Batch algorithm (independently implemented)
Bound total admissions (initial 128), using simple keyed FIFO lanes with global oldest-ready selection and max queue age. Compatibility includes exact model/version/runtime/device, shape/dtype and explicit model-specific semantics. Queue individual request futures with ID, monotonic deadline, enqueue time, lease. Select oldest live first; drain matching live entries until size 1/2/4/8/16/32 or max wait (initial 5 ms); cap outstanding executor tasks; preserve original ordered mapping even when requests cancel; check output batch cardinality, complete exactly once, release leases/accounting finally. Test full/partial batch, mixed keys and expiry before and during execution. FIFO oldest-key selection avoids starvation; priority is optional, not exposed until validated fairness. Document O(1) deque operations and O(number of allowed lanes) selection, cap lanes by registered model/version and supported shapes.

## Implementation stages and acceptance
| Milestone | Functional exit gate | Phase status |
|---|---|---|
| 0 | Hardware inventory, architecture, interactive design prototype; owner approval | Proposed/awaiting approval |
| 1 | Separate local repository, trusted digit CNN, typed REST registry/load/infer/unload, exact version, SQLite, real CPU output | Not started |
| 2 | Global bounded queue + dynamic batching, cancellations/deadlines/leases, concurrent output mapping; overload returns documented status | Not started |
| 3 | ONNX CPU parity for identical weights, supported INT8 conversion and held-out quality/size comparison, original artifacts unchanged | Not started |
| 4 | Reproducible benchmark CLI/jobs with actual metadata/timings, JSON/CSV, structured logs, low-cardinality metrics, system resources | Not started |
| 5 | React/TypeScript/Vite workspace integrated with real API, loading/empty/error/offline and accessibility; all prototype screens wired | Not started |
| 6 | Admin/inference token roles, origin restrictions, payload/path/rate limits, Docker Compose CPU smoke, CI configured and run where possible | Not started |
| 7 | Fresh environment install, coverage, named benchmark trials, real screenshots/demo, README/architecture/interview guide, GitHub-readiness audit | Not started |

### V1.0 prioritized
- Real MNIST CNN baseline on CPU, separate PyTorch and ONNX runtime, validated supported INT8, model registry and lifecycle, scheduler, batching and inference API.
- Single process with bounded workers/queues, explicit limits and cancellation/deadlines; typed FastAPI/Pydantic/Uvicorn, SQLite, NumPy, PyTorch CPU, ONNX and ONNX Runtime; React + TypeScript + Vite, suitable charts. Pin tested compatible dependencies.
- Real 10 screens: Home, Overview, Model Registry, Inference Playground, Optimization Lab, Benchmarks, Requests, Resources, Logs, Documentation.
- Protected API, health/readiness, Prometheus metrics and structured bounded history. Docker CPU deployment and CI, tests and documentation.
- MobileNet/ResNet and DistilBERT after baseline stable and licenses/dataset/runtime confirmed. Object detection and GPU optional. GPU-ready abstraction; no GPU claims until tested. Distributed workers, LLM continuous batching/KV cache, Kubernetes, Grafana are optional; keep MVP manageable.

### Measurement plan
Separate warm-up from measured trials, control hardware, seed, inputs, worker/thread settings, execution provider and duration. Measure batch 1 vs batching sweep and runtime parity, then supported INT8. Record successful/failed/timeout/overload counts, throughput, goodput, p50/p90/p95/p99, mean/min/max, queue and execution percentiles, memory, CPU, GPU if available, model size and cold/warm load. Classifier quality measured on held-out evaluation set separate from calibration; do not infer accuracy from synthetic inputs. Repeated like-for-like trials; preserve evidence and negative outcomes. Targets from guide are experimental, not guarantees. Tests use isolated fixtures and temp metadata. Aim for meaningful core test coverage >=85%, not superficial assertions. Security gates: auth/role, path traversal, malicious/invalid artifacts, payload shape/size caps, queue overflow, sensitive log redaction, safe shutdown. Docker and CI claims only after actual verified runs. Public GitHub creation/push requires owner approval, MIT decision per owner; no weights/private data/secrets in Git.

## Phased timeline
The PDF's 80–120 focused hours (~4–6 weeks at part-time manual pace) is a realistic full student implementation estimate. Assisted development can compress initial scaffold and MVP; aim for a usable CPU-first foundation and scheduler in a few build sessions, then optimization and real evidence, followed by integrated UX, security and release testing. Do not promise fixed completion dates or 1.5–3x throughput. Prioritize acceptance gates and document blockers.

## Interface direction
User's 51-second reference recording shows a clean light editorial product page with sticky rounded product navigation, large typography, roomy content, horizontal cards and subtle scroll reveals. Adopt these principles without copying branding. Landing uses a light interface and original animated architecture illustration; workspace adopts dark charcoal + restrained cyan per engineering guide. The clickable design prototype is entirely simulated. Operational data must be replaced with actual backend responses before release. No model inference, benchmarks or optimization are executed. Existing projects unchanged. Next: owner approves prototype, then Phase 1.
