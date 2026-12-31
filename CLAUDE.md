# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Guidelines
- Don't make assumptions. If requirements are ambiguous or incomplete,
  ask me clarifying questions, as many as needed, before writing code.

## Project direction

This is a standalone fork (`ohjho/simple-jev`) of `featherless-ai/simple-jev`. The goal is to turn the FastAPI classifier server into a HuggingFace Space on ZeroGPU with API and MCP support. Work happens on the `hfs` branch.

- Never open PRs or issues on the parent, and don't contribute upstream. `gh pr create` can default to the parent in a fork, so pass `--repo ohjho/simple-jev`.
- There is no need to keep the diff upstream-friendly.

## Commands

Run everything from the repository root. The server needs Python 3.12+.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
python -m pip install -e './hf-server[test]'      # add ,laya for the Laya backend

# Small model on CPU; serves http://127.0.0.1:8000 (/docs, /health, /v1/models)
python hf-server/hf_server.py --model Qwen/Qwen3.5-0.8B --device cpu --dtype float32 \
  --classifier-prompt-policy baseline --max-model-len 4096 --max-batch-size 4 --max-batch-tokens 4096

# Server and shared-module tests (tiny random models, no weight downloads)
python -m pytest -c hf-server/pyproject.toml common/tests hf-server/tests -q
python -m pytest -c hf-server/pyproject.toml hf-server/tests/test_api.py -q      # one file
python -m pytest -c hf-server/pyproject.toml hf-server/tests -k test_name -q     # one test

# Other subprojects
python -m pytest RFDT/tests -q
python -m unittest discover -s eval -p 'test_*.py'
```

`-c hf-server/pyproject.toml` is required for the server tests: it sets the import paths and asyncio mode. No linter is configured.

Some vision tests use processors from the local Hugging Face cache and skip when a checkpoint's processor files are absent. Set `HF_VISION_TEST_CACHE` to use a different cache folder.

## Space

`space/` is the Gradio app for `GF-John/simple-jev`: one tool, `decide`, served as a web page, API and MCP tool. On the Space, Gradio adds the Space name to the MCP tool, so clients see `simple_jev_decide`.

- `space/app.py`: the UI, input checks and the `decide` function. Its docstring is the MCP tool description. Component default values become MCP defaults, so never put example text there; `demo.load` fills in the example instead.
- `space/inference.py`: `load_services()` loads every model into main-process memory at startup. ZeroGPU workers are forked from that process, so they inherit all the models, and `GpuSlot` moves the requested one to the GPU. Load models only at startup: a worker forked earlier would not see a later one.
- `ZeroGpuBackend` and `ZeroGpuClefBackend` replace the model backend inside `DecisionService`. Only `run_on_gpu` uses GPU quota. It returns bad-input errors instead of raising, because an exception makes ZeroGPU discard the worker and its loaded model.
- `space/gradio_mcp_listfiles_patch.py` works around Gradio's broken MCP schema for multiple files.

Measured on ZeroGPU on 2026-12-31: 104 GB memory limit, 16 CPUs, weights move to the GPU at 3.2-3.9 GB/s, downloads run at about 1.1 GB/s, and mounted model repos read at about 0.4 GB/s. The three models use about 52 GB of memory. Loading from a mount inside the GPU call took 22-44 seconds, so don't.

Tests (tiny models, no downloads): `python -m pytest -c hf-server/pyproject.toml space/tests -q`. They also need `spaces`, `loguru` and `gradio[mcp]`.

For live checks with real photos, use the images in the sibling checkout `../pydecide/assets`. Both are sheets of running-shoe crops: `109875254.jpg` shows one shoe model throughout, and `109875023.jpg` includes an odd red shoe. They are not tracked in git there, so don't copy them into this repo.

### Deployment

Pushing to `hfs` runs `.github/workflows/deploy-space.yml` when the Space's files change. `scripts/deploy_space.py` collects `space/`, the `hf-server` modules, `common/` and `LICENSE` into one folder and uploads it, deleting anything else on the Space. `--stage DIR` collects the files without uploading. Don't push this repo to the Space with git: its history contains raw binaries. If the Space starts using another folder, add it to both the script and the workflow's `paths`.

## Architecture

The server never generates text. It reads next-token logits for each question's allowed answer labels and builds the JSON response from those scores. A request has `state` or `messages` (exactly one) plus `questions`, each of type `choice`, `score`, or `noul` (truth/support). Each question is one scoring "branch".

Request flow for the default `transformers` backend, mostly in `hf-server/hf_server.py`:

1. `attach_routes`: `POST /v1/classifier` (alias `/v1/systemone`) validates a `ClassifierRequest` and cancels work if the client disconnects.
2. `DecisionService.classify`: enforces limits and queue admission (429 when full). Service concurrency is 1, so batching happens only within a request.
3. `PromptCompiler.compile`: turns the shared `PromptPlan` into token IDs using the model's chat template, and checks that each answer label is exactly one token at the answer boundary.
4. `HFBackend._score`: runs the common token prefix once, copies that KV cache for batched question suffixes, and returns only the label logits, on CPU. Image requests go to `hf_vision.score_vision`.
5. `common.build_response`: converts logits to answers.

`load_service(...)` loads a model and returns a `DecisionService` without starting HTTP; `create_app(service)` builds the FastAPI app, and `attach_routes(app, get_service)` adds the classifier routes to an existing app. These are the entry points for embedding the classifier in another app, such as the Space.

Model work runs in a worker thread (`asyncio.to_thread`) under a thread lock, with cooperative cancellation through a `threading.Event`. The Space bypasses this and calls `HFBackend._score` directly inside its GPU worker.

### Backends

`--backend laya` (`LayaBackend`) and `--backend clef` (`hf_clef.py`, with the vendored `clef_native/`) implement `classify_native`. `DecisionService` detects that method and skips the compiler, prompt policies, and `common` scoring.

### `common/` and prompt versions

`common/` holds engine-independent request validation, prompt text, and scoring. It is a plain source folder, bundled into the `hf-server` package at build time and otherwise found through the sibling path, so keep `common/`, `hf-server/`, and `RFDT/` together. RFDT training reuses `PromptCompiler`.

`v1` prompt text and scoring are frozen (`common/PROMPT_STRUCTURE_V1.md`). Changes to wording, labels, or scoring rules need a new version, not edits to `v1`.

### Prompt policies

`hf_prompt_policies.py` layers alternative prompt formats on top of `v1`, chosen at startup. With no `--classifier-prompt-policy`, the server matches the model's config dimensions (not its name) against `KNOWN_PROFILES` and falls back to `baseline` with a warning. `hf-server/README.md` lists the selections.

Policies other than `baseline` score `noul` as a temporary yes/no Choice, except `strict_mix_repeat2`. The legacy policies (`examples_binary`, `repeat_state`, `strict_mix_repeat2`) accept `state` only, not `messages`.

## Things to know

- Over-limit requests are rejected with 422, never truncated.
- `ENABLE_OPEN_JEV_ADVANCED_METRICS=1` adds timing and metadata to responses.
- `.gitignore` excludes all dotfiles except `.git*`, so files such as `.claude/` or `.python-version` need `git add -f`.
- `experiments/` and `eval/benchmarks/` are not used by the server at runtime. `hf-server/tests` does import from `experiments/vision_validation`.
- The upstream `website/` and `demos/` folders were removed from this fork. `scripts/export_eval_page.py` wrote into `website/` and no longer has a target.

Full request, response, and flag details are in `hf-server/API_REFERENCE.md`; image handling is in `hf-server/VISION.md`.
