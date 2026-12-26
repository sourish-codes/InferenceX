# Architecture decision records
1. Single async API process rather than multiple Uvicorn workers: shared in-memory queue, predictable lifecycle and no distributed coordination, lower maximum scaling.
2. FIFO bounded global deque rather than unbounded priority queue: predictable resource bound and oldest-ready fairness; O(Q) matching scans limited by Q.
3. CPU and trusted MNIST model first: reproducible, measurable laptop workflow; other task adapters and GPU execution deferred.
4. Runtime abstractions: model algorithms delegated to PyTorch/ONNX; original engineering is serving logic.
5. SQLite for persistent registry and benchmark reports; in-memory request trace and metrics with retention bounds; no plaintext inputs in logs.
6. Local convenience browser session: usability in single-user loopback environment; no public security boundary. Admin and inference bearer API roles separated, strict network/origin limits.
7. Real evidence over flattering metrics: quantization reduces size, ONNX FP32 was faster than INT8 for the observed CPU graph; report both.
8. React/TypeScript UI integrated with actual endpoints; no simulated operational values in released workspace. Prototype separate folder retained.
