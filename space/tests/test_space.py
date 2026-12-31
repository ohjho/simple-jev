"""Space app tests: tiny random models, no downloads, no ZeroGPU."""
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "space"), str(ROOT / "hf-server"), str(ROOT / "hf-server/tests")]

import inference
from hf_server import HFBackend
from test_clef import backend as clef_backend, request as clef_request
from test_vision import compiled_images, tiny_model

GEMMA, QWEN, CLEF = "google/gemma-4-12B-it", "Qwen/Qwen3.5-4B", "Cloudflare/clef-flash"
QUESTIONS = json.dumps({"ok": {"type": "noul", "instructions": "Fine?"}})


@pytest.fixture(autouse=True)
def separate_process(monkeypatch):
    """Pickle everything that crosses to the GPU worker, as ZeroGPU does."""
    monkeypatch.setattr(inference, "_SLOT", inference.GpuSlot())
    run = inference.run_on_gpu
    monkeypatch.setattr(inference, "run_on_gpu",
                        lambda *args: pickle.loads(pickle.dumps(run(*pickle.loads(pickle.dumps(args))))))


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(inference, "load_services", dict)
    sys.modules.pop("app", None)
    import app
    return app


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4_unified"])
async def test_worker_scores_match_direct_backend(family, monkeypatch):
    direct = HFBackend(tiny_model(family))
    monkeypatch.setitem(inference._BACKENDS, QWEN, direct)
    compiled = compiled_images(family)
    expected = (await direct.score(compiled)).logits
    actual = (await inference.ZeroGpuBackend(QWEN).score(compiled)).logits
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[key], expected[key]) for key in expected)
    assert inference.TIMING.get()["scoring_seconds"] >= 0


async def test_clef_worker_matches_direct_backend(monkeypatch):
    direct = clef_backend()
    monkeypatch.setitem(inference._BACKENDS, CLEF, direct)
    service = inference.register(CLEF, SimpleNamespace(backend=direct, compiler=None))
    request = clef_request().model_copy(update={"model": CLEF})
    assert await service.classify(request) == await direct.classify_native(request)


async def test_bad_input_is_returned_by_worker_not_raised(monkeypatch):
    def fail(*_):
        raise ValueError("too wide")
    monkeypatch.setitem(inference._BACKENDS, QWEN, SimpleNamespace(model=torch.nn.Linear(1, 1), _score=fail))
    assert inference.run_on_gpu(QWEN, [], 1) == (None, None, "too wide")
    with pytest.raises(ValueError, match="too wide"):
        await inference._run(QWEN, [], 1)


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU")
def test_gpu_slot_swaps_models_without_changing_weights():
    device = "cuda" if torch.cuda.is_available() else "mps"
    models = {name: torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4)) for name in "ab"}
    before = {name: {k: v.clone() for k, v in m.state_dict().items()} for name, m in models.items()}
    slot = inference.GpuSlot()
    assert [slot.use(name, models[name], device) for name in "aabab"] == [True, False, True, True, True]
    assert {p.device.type for p in models["b"].parameters()} == {device}
    assert {p.device.type for p in models["a"].parameters()} == {"cpu"}
    slot.evict()
    for name, model in models.items():
        assert all(torch.equal(value, before[name][key]) for key, value in model.state_dict().items())


def test_requested_gpu_time_is_bounded():
    assert [inference.gpu_seconds(name, None, 2000) for name in (QWEN, CLEF, GEMMA)] == [13, 18, 21]
    assert inference.gpu_seconds(GEMMA, None, 10**9) == 120


def test_request_uses_state_for_text_and_messages_for_images(app, tmp_path):
    text = app._build_request("hello", QUESTIONS, None, GEMMA)
    assert (text.state, text.messages) == ("hello", None)
    Image.new("RGBA", (3000, 600), "red").save(tmp_path / "wide.png")
    blocks = app._build_request("", QUESTIONS, [str(tmp_path / "wide.png")], GEMMA).messages[0].content
    assert [block["type"] for block in blocks] == ["image_url"]
    assert blocks[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("text, questions, message", [
    (" ", QUESTIONS, "Provide text, images, or both"),
    ("x", "", "Provide at least one question"),
    ("x", "{oops", "not valid JSON"),
    ("x", '{"a": {"type": "choice", "instructions": "?", "criteria": {"one": null}}}', "at least 2 items"),
])
async def test_bad_requests_return_errors(app, text, questions, message):
    result = await app.decide(text, questions, None, GEMMA)
    assert message in result["errors"][0] and result["answers"] == {}


def test_tool_schema_has_no_example_defaults(app):
    from gradio.mcp import GradioMCPServer
    server = GradioMCPServer(app.demo)
    assert list(server.tool_to_endpoint) == ["decide"]
    schema = server.get_input_schema("decide")[0]
    assert "$ref" not in json.dumps(schema)
    fields = schema["properties"]
    assert not fields["text"].get("default") and not fields["questions"].get("default")
    assert fields["model"]["default"] == GEMMA


def test_staged_space_is_self_contained(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from deploy_space import stage
    stage(tmp_path)
    names = {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if path.is_file()}
    assert {"app.py", "inference.py", "README.md", "requirements.txt", "LICENSE", "hf_server.py", "hf_clef.py",
            "common/__init__.py", "clef_native/LICENSE", "clef_native/NOTICE"} <= names
    assert not any("tests" in name or "__pycache__" in name for name in names)
