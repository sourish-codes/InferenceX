# Changelog

## 0.1.0 — local CPU inference-serving release
- Implemented independent bounded scheduling, version-aware model lifecycle, exact request mapping, deadlines and cancellation.
- Added actual PyTorch FP32 / ONNX FP32 / calibrated ONNX INT8 digit runtimes, measured held-out evaluation and benchmark sweep.
- Added FastAPI and protected local React/TypeScript console with real request, optimization, benchmark and resource data.
- Added report exports, SQLite registry/history, structured logs, local role tokens and bounds.
- Added Windows tests, Docker smoke, dependency checks and reproducible project documentation. Remote CI unverified until publication. See docs/verification.md.
