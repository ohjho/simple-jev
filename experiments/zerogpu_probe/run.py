"""Call the deployed probe in order and append each result to a JSON-lines file.

Usage: python run.py results.jsonl [SPACE_OR_URL]
"""
import json
import sys

from gradio_client import Client
from huggingface_hub import get_token

STEPS = [
    ("host",),
    # First touch of each model is the cold mount read.
    ("load_cpu", "qwen3.5-4b", "mount"),
    ("gpu_run", "qwen3.5-4b", "mount", "inherited", False, 60),
    ("gpu_run", "qwen3.5-4b", "mount", "inherited", False, 60),  # is the worker reused?
    ("gpu_run", "qwen3.5-4b", "mount", "direct", True, 60),
    ("read_files", "gemma-4-12b", "mount", 4),
    ("load_cpu", "gemma-4-12b", "mount"),
    ("gpu_run", "gemma-4-12b", "mount", "inherited", False, 90),  # can a reused worker see it?
    ("gpu_run", "gemma-4-12b", "mount", "direct", True, 120),
    ("read_files", "qwen3.5-4b", "download", 10),
    ("host",),
]

path, target = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "GF-John/simple-jev"
client = Client(target, token=None if target.startswith("http://127.") else get_token())
with open(path, "a") as log:
    for name, *args in STEPS:
        try:
            result = client.predict(*args, api_name=f"/{name}")
        except Exception as error:  # keep going: a failed step is also a finding
            result = {"error": f"{type(error).__name__}: {error}"}
        line = json.dumps({"step": name, "args": args, "result": result})
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
