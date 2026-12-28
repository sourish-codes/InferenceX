"""Create a portable, allowlisted summary of the six paired digit benchmark runs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

STAT_KEYS = ("p50", "p90", "p95", "p99", "mean", "min", "max")
CONFIG_KEYS = ("concurrency", "max_batch", "max_wait_ms", "warmup_seconds", "duration_seconds", "workers", "seed")

def summarize(directory):
    trials = []
    for repeat, suffix in enumerate(("", "-2", "-3"), 1):
        for device, version in (("cpu", "torch-fp32"), ("cuda", "torch-fp32-cuda")):
            path = Path(directory) / f"{device}-benchmark{suffix}.json"
            data = path.read_bytes()
            d = json.loads(data)
            assert d["status"] == "complete" and d["version"] == version and d["model_id"] == "digit-cnn"
            assert d["device"] == ("cpu" if device == "cpu" else "cuda:0")
            assert d["raw_samples"] == len(d["raw"]) == d["success"] + d["failed"] and not d["raw_truncated"]
            assert sum(x["status"] == "ok" for x in d["raw"]) == d["success"]
            trial = {k: d[k] for k in ("model_id", "version", "device", "runtime", "precision", "model_sha256", "model_bytes", "wall_seconds", "success", "failed", "throughput", "raw_samples")}
            trial.update(repeat=repeat, source_sha256=hashlib.sha256(data).hexdigest(), config={k:d["config"][k] for k in CONFIG_KEYS})
            for k in ("client_ms", "queue_ms", "execution_ms", "actual_batch_size"):
                trial[k] = {stat:d[k][stat] for stat in STAT_KEYS}
            trials.append(trial)
    assert len({t["model_sha256"] for t in trials}) == 1
    assert all(t["config"] == trials[0]["config"] for t in trials)
    metrics = {}
    for device in ("cpu", "cuda:0"):
        rows = [t for t in trials if t["device"] == device]
        metrics[device] = {"median_throughput":median(t["throughput"] for t in rows), "median_p95_ms":median(t["client_ms"]["p95"] for t in rows), "success":sum(t["success"] for t in rows), "failed":sum(t["failed"] for t in rows)}
    cpu, gpu = metrics["cpu"], metrics["cuda:0"]
    return {"scope":"Short direct-engine trials, excludes HTTP. Raw samples remain local; only numerical evidence and hashes are exported.","trials":trials,"metrics":metrics,"cuda_over_cpu_throughput":gpu["median_throughput"]/cpu["median_throughput"],"cuda_p95_reduction_percent":100*(1-gpu["median_p95_ms"]/cpu["median_p95_ms"])}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path(".inferencex"))
    p.add_argument("--output", type=Path, default=Path("benchmarks/windows-cuda-paired.json"))
    a = p.parse_args()
    a.output.write_text(json.dumps(summarize(a.input), indent=2)+"\n",encoding="utf-8")
