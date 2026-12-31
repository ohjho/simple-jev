---
title: Simple Jev
emoji: 📚
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
license: apache-2.0
short_description: Structured decisions about text and images, API and MCP
tags:
  - mcp-server
models:
  - google/gemma-4-12B-it
  - Qwen/Qwen3.5-4B
  - Cloudflare/clef-flash
---

# Simple Jev

Ask structured questions about text or images. The model scores the answers you allow instead of writing
free text, so every answer is one of your options.

One tool, `decide`, handles three question types, which you can mix in a single call:

| Type | What it does |
|---|---|
| `choice` | Picks one option from a list |
| `score` | Rates the input on an ordered scale |
| `noul` | Judges how true a statement is, from 0 to 1 |

## Models

| Model | Size | Notes |
|---|---|---|
| `google/gemma-4-12B-it` (default) | 24 GB | Best tested text accuracy of the three |
| `Qwen/Qwen3.5-4B` | 9 GB | Smallest and fastest to load |
| `Cloudflare/clef-flash` | 19 GB | Built for classification; not benchmarked in this project |

The first call to a model takes a few extra seconds while it moves to the GPU. GPU time counts against the
caller's ZeroGPU quota.

## Use it from Python

```python
import json
from gradio_client import Client

client = Client("GF-John/simple-jev", token="hf_...")  # your token, so your own quota applies
result = client.predict(
    text="I was charged twice this month. Please refund one payment.",
    questions=json.dumps({
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "Payments and refunds", "technical": None}},
        "wants_refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    }),
    images=None,
    model="google/gemma-4-12B-it",
    api_name="/decide",
)
print(result["summary"])
```

## Use it over MCP

Connect an MCP client to `https://gf-john-simple-jev.hf.space/gradio_api/mcp/`. The tool is listed as
`simple_jev_decide`.

## Limits

Each call takes up to 32 questions, 8 images and 16,384 tokens per prompt. Longer input is rejected, not cut.

## Credits

Based on [featherless-ai/simple-jev](https://github.com/featherless-ai/simple-jev), modified to run on
ZeroGPU. The source is at [ohjho/simple-jev](https://github.com/ohjho/simple-jev). Apache 2.0; the bundled
CLEF code in `clef_native/` is from Cloudflare, also Apache 2.0.
