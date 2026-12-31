"""Run Simple Jev models on ZeroGPU.

Every model is loaded into main-process memory at startup. GPU workers are forked from
that process, so each one starts with all the models and moves only the requested model
to the GPU. A worker can serve several calls, and keeps its last model on the GPU.

Prompt building, tokenizing, validation and answer building run in the main process, so
only the model pass uses the caller's GPU quota.
"""
import spaces  # must be imported before torch

import asyncio
import gc
import sys
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path

import torch

# In this repository the server code is a sibling folder; on the Space it is next to this file.
_SERVER = Path(__file__).resolve().parents[1] / "hf-server"
if _SERVER.is_dir():
    sys.path.insert(0, str(_SERVER))

from hf_clef import REVISIONS as CLEF_REVISIONS
from hf_server import BackendResult, CompiledRequest, DecisionService, load_service, unique_prompt_tokens

MAX_TOKENS = 16384  # per compiled prompt
MAX_QUESTIONS = 32
CONCURRENCY = 2  # requests running at once, across the app


@dataclass(frozen=True)
class ModelSpec:
    revision: str
    size_gb: float
    backend: str = "transformers"


MODELS = {
    "google/gemma-4-12B-it": ModelSpec("43c9d014b231474fa7212dbb48a762566c2b255d", 23.9),
    "Qwen/Qwen3.5-4B": ModelSpec("851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 9.1),
    "Cloudflare/clef-flash": ModelSpec(CLEF_REVISIONS["Cloudflare/clef-flash"], 19.1, "clef"),
}
DEFAULT_MODEL = "google/gemma-4-12B-it"

TIMING = ContextVar("gpu_timing", default=None)  # GPU timing of the current request
_BACKENDS = {}  # model name -> loaded backend; filled at startup, inherited by GPU workers


class GpuSlot:
    """Hold at most one model on the GPU, keeping its CPU weights so it can be swapped out."""

    def __init__(self):
        self.name = None
        self._cpu = []  # (tensor, its CPU data) for everything moved so far

    def use(self, name, model, device):
        """Put `model` on `device`, evicting any other. Returns True if it had to be moved."""
        if self.name == name:
            return False
        self.evict()
        for tensor in (*model.parameters(), *model.buffers()):
            self._cpu.append((tensor, tensor.data))
            tensor.data = tensor.data.to(device)
        self.name = name
        return True

    def evict(self):
        self.name = None
        while self._cpu:
            tensor, data = self._cpu.pop()
            tensor.data = data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_SLOT = GpuSlot()


def gpu_seconds(name, job, tokens):
    """GPU time to request: loading the model, plus the prompt, plus a margin.

    Measured on the Space: weights move at 3.2-3.9 GB/s and Gemma-4-12B reads about
    4,400 tokens/s. Both are rounded down here. Callers need this much quota left to
    start, but are charged only for the time used.
    """
    return min(120, round(8 + MODELS[name].size_gb / 2 + tokens / 2500))


@spaces.GPU(duration=gpu_seconds)
def run_on_gpu(name, job, tokens):
    """Score one prepared request. Returns (logits, metrics, error).

    Bad input is returned, not raised: an exception would make ZeroGPU discard the
    worker, along with the model it has already loaded.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_num_threads(1)  # CPU thread pools do not survive the fork
    backend = _BACKENDS[name]
    start = time.perf_counter()
    try:
        moved = _SLOT.use(name, backend.model, device)
        if device == "cuda":
            torch.cuda.synchronize()
        loaded = time.perf_counter()
        if MODELS[name].backend == "clef":
            logits = [values.tolist() for values in backend.score(job)]
        else:
            result = backend._score(CompiledRequest(None, job), threading.Event())
            logits = {key: values.tolist() for key, values in result.logits.items()}
    except ValueError as error:
        return None, None, str(error)
    return logits, {"model_load_seconds": round(loaded - start, 2) if moved else 0.0,
                    "scoring_seconds": round(time.perf_counter() - loaded, 2)}, None


async def _run(name, job, tokens):
    logits, metrics, error = await asyncio.to_thread(run_on_gpu, name, job, tokens)
    if error is not None:
        raise ValueError(error)
    TIMING.set(metrics)
    return logits


class SerialCompiler:
    """Build one prompt at a time: tokenizers are not safe to share between threads."""

    def __init__(self, compiler):
        self._compiler, self._lock = compiler, asyncio.Lock()

    async def compile_async(self, request):
        async with self._lock:
            return await self._compiler.compile_async(request)


class ZeroGpuBackend:
    """Stand-in for HFBackend that scores compiled requests in a GPU worker."""

    def __init__(self, name):
        self._name = name

    async def score(self, compiled):
        # The worker needs only token IDs and image tensors, not the message text.
        job = [replace(branch, messages=[]) for branch in compiled.branches]
        sequences = [branch.token_ids for branch in job]
        has_images = any(branch.model_inputs is not None for branch in job)
        # Questions about images may not be able to share the prompt, so allow for repeats.
        tokens = sum(map(len, sequences)) if has_images else unique_prompt_tokens(sequences)
        logits = await _run(self._name, job, tokens)
        return BackendResult({key: torch.tensor(values) for key, values in logits.items()}, {})


class ZeroGpuClefBackend:
    """Stand-in for ClefBackend: encode here, score in a GPU worker, build answers here."""

    native_format, usage_accounting = "clef-native", "joint_schema_sequence_tokens"

    def __init__(self, name, backend):
        self._name, self._backend, self._lock = name, backend, asyncio.Lock()

    async def classify_native(self, request):
        async with self._lock:
            encoded = await asyncio.to_thread(self._backend.encode, request)
        logits = await _run(self._name, encoded, len(encoded.input_ids))
        return self._backend.respond(request, encoded, [torch.tensor(values) for values in logits])


def register(name, service):
    """Keep a loaded service's model for GPU workers and return a service that uses them."""
    backend = _BACKENDS[name] = service.backend
    if MODELS[name].backend == "clef":
        compiler, remote = None, ZeroGpuClefBackend(name, backend)
    else:
        compiler, remote = SerialCompiler(service.compiler), ZeroGpuBackend(name)
    return DecisionService(name, compiler, remote, concurrency=CONCURRENCY,
                           max_request_branches=MAX_QUESTIONS, advanced_metrics=False)


def load_services():
    """Download and load every model into main-process memory. Call before serving."""
    services = {}
    for name, spec in MODELS.items():
        start = time.perf_counter()
        service = load_service(name, revision=spec.revision, backend=spec.backend, device="cpu",
                               max_model_len=MAX_TOKENS, max_request_branches=MAX_QUESTIONS)
        model = service.backend.model
        for tensor in (*model.parameters(), *model.buffers()):
            # Weights can be lazy views of the file. Copy them so no GPU call waits on the disk.
            tensor.data = tensor.data.clone()
        services[name] = register(name, service)
        print(f"Loaded {name} in {time.perf_counter() - start:.0f}s", flush=True)
    return services
