# InferenceX: 50 project-specific interview questions
Understand the implementation, test results and limitations; do not claim library kernels or GPU/distributed features as original work.

### 1. Training vs inference?
Training updates weights; inference executes fixed learned weights on input. Serving emphasizes latency, throughput and reliability.

### 2. Why InferenceX distinct from VisionEdge?
VisionEdge demonstrates model applications; InferenceX concentrates on model execution infrastructure, scheduling and measurements.

### 3. What did you implement independently?
Registry lifecycle, leases, bounded FIFO scheduler, compatibility dynamic batching, response fan-out, cancellation/deadline behavior, benchmarks, APIs and UI integration.

### 4. What relies on libraries?
PyTorch and ONNX Runtime perform native tensor execution; NumPy handles tensor arrays; FastAPI/Pydantic HTTP validation; SQLite persistence; React UI.

### 5. Request path?
Validate auth and schema, resolve exact version, acquire lease, admit queue, batch compatible inputs, execute off-loop, split outputs and record timing.

### 6. What is dynamic batching?
Collect arriving compatible requests until max size or wait window, execute together, resolve individual futures.

### 7. Static batching?
A preselected batch formed before execution; dynamic groups requests at arrival.

### 8. Continuous batching?
Token-generation sequence membership changes between steps. Not implemented for this fixed-shape classifier.

### 9. Compatibility key?
Exact model ID/version/runtime/device, shape and dtype; prevents incorrect mixing.

### 10. Why not batch across models?
Different weights or input/output semantics cannot share the same native invocation.

### 11. Latency/throughput trade-off?
Batch waiting adds latency; larger invocations amortize overhead. Measure workload-specific optimum.

### 12. What if queue is full?
Reject with 429, increment rejection metrics, release lease. No unbounded growth.

### 13. What queue structure?
Bounded deque; enqueue/pop O(1), compatibility scan O(Q), cap Q=128.

### 14. How preserve fairness?
Oldest live request starts next batch; scan only matches without reordering others. Priority scheduling deferred.

### 15. What is backpressure?
Reject or delay admission when capacity is saturated; prevents resource exhaustion.

### 16. What does a deadline mean?
Monotonic request expiration; queued work skipped; running native result discarded if tardy.

### 17. Cancellation during execution?
Resolve request terminal once, retain lease until native execution really returns.

### 18. Why shield futures?
Client timeout must not corrupt the worker-owned completion state.

### 19. How prevent result mix-ups?
Batch list preserves original order, output cardinality validated, map by index even after cancellations.

### 20. What if runtime output count differs?
Fail entire affected batch without ambiguous remapping; release all leases.

### 21. Concurrency vs parallelism?
Concurrency overlaps requests; parallelism executes computational work simultaneously.

### 22. Why off-event-loop execution?
Native inference is blocking; moving it to bounded executor avoids blocking API I/O.

### 23. What about Python GIL?
Native framework kernels may release GIL; Python scheduling remains lightweight. Measure rather than assume parallel speedup.

### 24. Why one worker initially?
Easier correctness, avoid oversubscribing four laptop cores; framework intra-op threads configured.

### 25. What is lifecycle lock?
Exclusive state-transition lock prevents conflicting load/unload and keeps version state consistent.

### 26. What is a model lease?
Reference count keeps a loaded model available until admitted work completes or is discarded.

### 27. How unload busy model?
Set draining, reject new admissions, await leases, close runtime; resume ready if drain timeout.

### 28. Why exact version?
Avoid surprising changes in weights or precision and preserve reproducibility.

### 29. Why persistent registry?
Metadata survives restart; runtime objects reload separately from registered state.

### 30. What is ONNX?
Portable graph representation with optimized execution providers.

### 31. What is dynamic input axis?
Batch dimension N changes while channel/height/width remain fixed; necessary for real batching.

### 32. FP32 vs FP16 vs INT8?
32-bit float, 16-bit float, 8-bit integer representations; lower precision can shrink size but may alter accuracy or speed.

### 33. How did you quantize?
Static QDQ INT8 per-channel for supported ops with 256 separately sampled training examples.

### 34. Why separate calibration and evaluation?
Avoid tuning against held-out test data; estimate generalization fairly.

### 35. Parity check?
Same representative inputs compared to PyTorch logits using tolerance, class agreement and held-out quality.

### 36. Actual accuracy result?
98.29% FP32; 98.11% INT8 on 10,000 official test digits; 0.18 percentage-point difference.

### 37. Actual size reduction?
427305 to 117856 bytes; 72.4% smaller than PyTorch artifact.

### 38. Why INT8 slower than ONNX FP32 here?
Quantization overhead, CPU kernels and small graph; report observed trade-off, not universal gain.

### 39. P95 definition?
95th percentile of observed successful latency samples; explicitly disclose sample selection.

### 40. Throughput?
Successful requests divided by elapsed seconds, report failure counts and load.

### 41. Why distinguish client vs runtime time?
Queue delays, scheduling and API serialization influence user latency; framework timing alone is incomplete.

### 42. Measured batching benefit?
PyTorch 827 to 2358 req/s median (2.85x) at 10 clients; direct engine only.

### 43. Why repeat benchmarking?
Control startup variability, use median of repetitions and preserve data including negative results.

### 44. What about 50 clients?
ONNX FP32 batch8 median 5386 req/s and P95 11.40ms versus 5815 req/s 2.81ms at 10 clients.

### 45. How protect model registration?
Trusted manifest, root-resolved paths, SHA-256, bounded trusted artifacts, known architecture weights_only, reject external ONNX data.

### 46. API key separation?
Admin lifecycle/jobs and inference-only bearer; local same-origin UI admin session is trusted single-user only.

### 47. How prevent sensitive logs?
No raw model inputs or tokens; safe error codes and bounded event history.

### 48. Why Docker and CI?
Repeatable environment and automated dependency/test/build checks; separate local versus remote evidence.

### 49. How would you scale next?
Coordinated queues, version-aware placement, isolated worker processes, GPU provider; then distributed routing and metrics.

### 50. What would you improve first?
Long sustained memory tests, better task-specific adapters, actual HTTP load curves and dedicated worker isolation before production.
