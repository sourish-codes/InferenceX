# Changelog

## 1.0.0 - verified CPU, CUDA and DirectML local release
- Verified all five approved CUDA model versions over real localhost HTTP and CUDA digit inference via the workspace.
- Preserved six paired CPU/CUDA digit trials with reproducible sanitized summaries and raw-report checksums.
- Documented optional GPU setup, measured throughput and latency, known limitations, and release verification.
- Preserved CPU and DirectML routes; upgraded compatible Vite and TypeScript dependencies.

## 0.1.0 — local CPU inference-serving release
- Implemented independent bounded scheduling, version-aware model lifecycle, exact request mapping, deadlines and cancellation.
- Added actual PyTorch FP32 / ONNX FP32 / calibrated ONNX INT8 digit runtimes, measured held-out evaluation and benchmark sweep.
- Added FastAPI and protected local React/TypeScript console with real request, optimization, benchmark and resource data.
- Added report exports, SQLite registry/history, structured logs, local role tokens and bounds.
- Added Windows tests, Docker smoke, dependency checks and reproducible project documentation. Remote CI unverified until publication. See docs/verification.md.

- Extended the approved model catalog to ResNet-18, MobileNetV3, SSDLite320, and English DistilBERT SST-2; explicit CPU and CUDA variants and verified DirectML digit GPU route.
- Added live task-specific input handling, detection boxes, strict no-fallback GPU checks, and independently measured model smoke reports.
- Updated the cream editorial interface, offline OpenAPI reference, reproducible model preparation with pinned DistilBERT hash checks, and private artifact exclusions.
