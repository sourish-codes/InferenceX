# Optional multi-model and CUDA extension

This extension adds typed task inputs and explicit per-version device routing through the existing bounded scheduler, model leases, request history, metrics and benchmark pipeline. The existing CPU digit/ONNX baseline remains independent.

## Optional environment on Windows

Use a separate virtual environment. For the verified driver capability (CUDA 13.1 reported by NVIDIA-SMI on this laptop), check the official PyTorch CUDA 13.0 wheel versions and support for the installed Python before installation.

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-dev.txt transformers safetensors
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

CPU and CUDA model versions are distinct. CUDA requests fail explicitly if CUDA is unavailable. No model fallback occurs; model loading remains capped at three simultaneous registered-ready/loading/draining runtime instances. Input decoding and preprocessing are bounded by image byte and dimension limits, fixed image sizes, and fixed 128-token text sequences. The historical ONNX FP32/INT8 variants remain CPU-only. This is not a production endpoint or an LLM text-generation platform.

Use `/v1/models/{id}/infer` with the exact version and exactly one of `pixels`, `image`, or `text`. Register/load authorized manifest versions before inference. `/v1/system/resources` provides measured CUDA device-wide memory and PyTorch process allocation when available.

Benchmarks accept `model_id` and `version`, with fixed MNIST held-out inputs or explicitly labeled synthetic images and example text. Synthetic throughput is not model quality. Do not claim GPU acceleration or model-family correctness until the target device smoke, CPU regressions and optional family tests pass. Object detection boxes use normalized resized-frame coordinates. Sentiment is an English text classifier, not an inference about a person's internal feelings.

## Sources
- PyTorch official CUDA install index: https://download.pytorch.org/whl/cu130
- Torchvision model weights: https://docs.pytorch.org/vision/stable/models.html
- DistilBERT model card: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
