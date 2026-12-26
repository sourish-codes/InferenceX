# Release readiness — 0.1.0

**Verified 27 December 2026.** This is a local educational AI infrastructure release, not an internet-facing production service.

| Gate | Local result |
|---|---|
| Native automated regression | 26 passed, 1 skipped (CUDA runtime not installed) |
| Fresh-source CPU rehearsal | 23 passed, 4 optional skips; newly trained FP32/INT8 artifacts |
| Frontend | TypeScript check and Vite production build passed |
| Docker/Compose | Rebuilt current image, non-root UID 10001, read-only container, localhost-only host binding, real digit result and `/docs` |
| Models | Five approved model families exercised via actual local APIs; DirectML digit GPU verified |
| Dependency scan | Base Python and npm: zero reported vulnerabilities in audited packages; local Torch build not indexed by audit |
| Optional dependency scan | Pillow advisory documented; restricted input path tested; TorchVision local build skipped |
| Repository hygiene | Only source, docs, dependency pins and measured reports; datasets, model binaries, runtime state, keys and archives excluded |
| Remote GitHub Actions | Configured, not yet run |

The clean-source CPU model was trained using the same short dataset subset and epoch count as the CI workflow, but the data came from the already-downloaded official checksum-validated cache. Its 94.52% FP32 and 94.19% INT8 held-out metrics are separate from historical checkpoint evidence. Full user-machine benchmark results remain in `benchmarks/`.

## Before publishing

1. Create the intended GitHub repository or use VS Code Publish Branch. Keep the MIT license and do not initialize a second unrelated repository history.
2. Push the existing `main` branch, then verify GitHub Actions runs. Run `workflow_dispatch` for the opt-in CPU family job; no GPU runner is presumed.
3. Review the documented [security limitations](../SECURITY.md). The optional model pack must stay local/trusted; do not publicly expose its API.
4. Do not upload the model/data directories, `.venv`, `.inferencex`, screenshots showing secrets, or archives of the full working directory.

Original project code uses MIT. Model weights/datasets and third-party dependencies have their own terms and are deliberately fetched or prepared by the user, not redistributed by the repository.
