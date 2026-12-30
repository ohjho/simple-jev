"""Temporary ZeroGPU probe: measures host limits, file reads, and model load times.

Every endpoint returns JSON. Only `gpu_run` uses GPU quota.
"""
import spaces  # must be imported before torch

import gc
import os
import shutil
import time
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText

GB = 1e9
# key: (repo, pinned revision). Each repo is also expected as a volume at /models/<key>.
MODELS = {
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "gemma-4-12b": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
}
MOUNT_ROOT = Path("/models")
SOURCES = ["mount", "download"]
MODES = ["inherited", "direct"]

CPU_MODELS = {}  # filled in the main process; a worker sees only what existed when it was forked
WORKER = {"calls": 0, "name": None, "model": None}  # state that survives while a worker is reused


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _memory():
    fields = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        key, _, value = line.partition(":")
        fields[key] = value
    out = {k: round(int(fields[k].split()[0]) * 1024 / GB, 2)
           for k in ("MemTotal", "MemAvailable") if k in fields}
    for label, paths in {
        "cgroup_limit": ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        "cgroup_used": ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    }.items():
        raw = next((v for v in map(_read, paths) if v), None)
        out[label] = round(int(raw) / GB, 2) if raw and raw.isdigit() else raw
    return out


def _memory_headroom():
    """Smallest free-memory figure we can see, in GB; None when nothing is readable."""
    m = _memory()
    options = [m["MemAvailable"]] if "MemAvailable" in m else []
    if isinstance(m["cgroup_limit"], float) and isinstance(m["cgroup_used"], float):
        options.append(m["cgroup_limit"] - m["cgroup_used"])
    return min(options) if options else None


def _path(name, source):
    if source == "mount":
        path = MOUNT_ROOT / name
        if not (path / "config.json").exists():
            raise gr.Error(f"{path} is not mounted")
        return path
    repo, revision = MODELS[name]
    return Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.jinja", "*.safetensors"]))


def _load(path, device):
    return AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map=device).eval()


def _size(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) / GB


def host():
    """Report memory, disk, CPU, mounts, and library versions."""
    disks = {}
    for path in ("/", "/tmp", str(Path.home()), "/data", *(str(MOUNT_ROOT / n) for n in MODELS)):
        if os.path.exists(path):
            usage = shutil.disk_usage(path)
            disks[path] = {"total_gb": round(usage.total / GB, 1), "free_gb": round(usage.free / GB, 1)}
    return {
        "memory_gb": _memory(),
        "disk": disks,
        "cpu_count": os.cpu_count(),
        "cpu_max": _read("/sys/fs/cgroup/cpu.max"),
        "model_mounts": [line for line in (_read("/proc/mounts") or "").splitlines() if str(MOUNT_ROOT) in line],
        "torch": torch.__version__,
        "cpu_models": list(CPU_MODELS),
        "pid": os.getpid(),
    }


def read_files(name, source, limit_gb):
    """Read up to limit_gb of weights in order and report the speed. No GPU."""
    start = time.perf_counter()
    path = _path(name, source)
    prepared = time.perf_counter()
    done, limit = 0, limit_gb * GB
    buffer = memoryview(bytearray(16 * 1024 * 1024))
    for file in sorted(path.glob("*.safetensors")):
        with open(file, "rb", buffering=0) as handle:
            while done < limit and (count := handle.readinto(buffer)):
                done += count
    seconds = time.perf_counter() - prepared
    return {"name": name, "source": source, "prepare_s": round(prepared - start, 2),
            "read_gb": round(done / GB, 2), "read_s": round(seconds, 2),
            "gb_per_s": round(done / GB / seconds, 2), "memory_gb": _memory()}


def load_cpu(name, source):
    """Load a model into main-process memory, replacing any other. No GPU."""
    CPU_MODELS.clear()
    gc.collect()
    start = time.perf_counter()
    path = _path(name, source)
    prepared = time.perf_counter()
    need = sum(f.stat().st_size for f in path.glob("*.safetensors")) / GB
    headroom = _memory_headroom()
    if headroom is not None and headroom < need * 1.15:
        return {"name": name, "skipped": "not enough memory", "need_gb": round(need, 1),
                "headroom_gb": round(headroom, 1), "memory_gb": _memory()}
    model = _load(path, "cpu")
    opened = time.perf_counter()
    # Weights can still be lazy views of the file, so copy them to force the real read.
    for tensor in (*model.parameters(), *model.buffers()):
        tensor.data = tensor.data.clone()
    done = time.perf_counter()
    CPU_MODELS[name] = model
    return {"name": name, "source": source, "prepare_s": round(prepared - start, 2),
            "from_pretrained_s": round(opened - prepared, 2), "copy_to_memory_s": round(done - opened, 2),
            "size_gb": round(_size(model), 2), "memory_gb": _memory()}


def _duration(name, source, mode, fresh, seconds, sent_at):
    return int(seconds)


@spaces.GPU(duration=_duration)
def _gpu_run(name, source, mode, fresh, seconds, sent_at):
    entered = time.time()
    start = time.perf_counter()
    WORKER["calls"] += 1
    out = {"name": name, "source": source, "mode": mode, "wait_for_gpu_s": round(entered - sent_at, 2),
           "pid": os.getpid(), "worker_calls": WORKER["calls"], "held_before": WORKER["name"],
           "cpu_copy_visible": name in CPU_MODELS}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out |= {"gpu": torch.cuda.get_device_name(), "vram_total_gb": round(total / GB, 1),
                "vram_free_gb": round(free / GB, 1)}

    if fresh or WORKER["name"] != name:
        WORKER.update(name=None, model=None)
        gc.collect()
        torch.cuda.empty_cache()
        begin = time.perf_counter()
        if mode == "inherited":
            if name not in CPU_MODELS:
                return out | {"skipped": "this worker has no CPU copy of the model"}
            # pop: .to() moves the weights in place, so this worker's CPU copy is used up
            model = CPU_MODELS.pop(name).to(_device())
        else:
            model = _load(_path(name, source), _device())
        _sync()
        elapsed = time.perf_counter() - begin
        WORKER.update(name=name, model=model)
        out |= {"to_gpu_s": round(elapsed, 2), "to_gpu_gb_per_s": round(_size(model) / elapsed, 2)}
    else:
        out["to_gpu_s"] = 0.0

    model = WORKER["model"]
    ids = torch.randint(100, 1000, (1, 2000), device=_device())
    out["forward_2000_tokens_s"] = []
    with torch.inference_mode():
        for _ in range(2):
            begin = time.perf_counter()
            model(input_ids=ids, logits_to_keep=1)
            _sync()
            out["forward_2000_tokens_s"].append(round(time.perf_counter() - begin, 3))
    if torch.cuda.is_available():
        out["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / GB, 1)
    return out | {"inside_gpu_call_s": round(time.perf_counter() - start, 2)}


def gpu_run(name, source, mode, fresh, seconds):
    """Put a model on the GPU and run it twice. Uses GPU quota."""
    if source == "download" and mode == "direct":
        _path(name, source)  # download outside the GPU call
    start = time.time()
    out = _gpu_run(name, source, mode, fresh, seconds, start)
    return out | {"round_trip_s": round(time.time() - start, 2)}


with gr.Blocks(title="Simple Jev: ZeroGPU probe") as demo:
    gr.Markdown("# Simple Jev\nTemporary app measuring model load times. The classifier will replace it.")
    model_in = gr.Dropdown(list(MODELS), value="qwen3.5-4b", label="Model")
    source_in = gr.Radio(SOURCES, value="mount", label="Read weights from")
    limit_in = gr.Slider(1, 25, value=4, label="Read at most (GB)")
    mode_in = gr.Radio(MODES, value="inherited", label="GPU load: CPU copy, or straight from files")
    fresh_in = gr.Checkbox(False, label="Reload even if the worker already holds the model")
    seconds_in = gr.Slider(20, 180, value=90, step=10, label="Requested GPU seconds")
    output = gr.JSON()
    # One shared slot: overlapping measurements would distort each other.
    shared = {"outputs": output, "concurrency_limit": 1, "concurrency_id": "probe"}
    gr.Button("Host").click(host, None, api_name="host", **shared)
    gr.Button("Read files").click(read_files, [model_in, source_in, limit_in], api_name="read_files", **shared)
    gr.Button("Load to CPU").click(load_cpu, [model_in, source_in], api_name="load_cpu", **shared)
    gr.Button("Run on GPU").click(gpu_run, [model_in, source_in, mode_in, fresh_in, seconds_in],
                                  api_name="gpu_run", **shared)

demo.queue(max_size=8)

if __name__ == "__main__":
    demo.launch()
