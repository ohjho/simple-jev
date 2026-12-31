![Simple Jev Mascot and Logo](./imgs/Simple-Jev-Logo.png)

# Simple Jev on Hugging Face Spaces

Ask structured questions about text or images and get answers your code can use. An open model scores the answers you allow instead of writing free text, so every answer is one of your options.

This is a standalone fork of [featherless-ai/simple-jev](https://github.com/featherless-ai/simple-jev), turned into a Hugging Face Space on ZeroGPU with an API and MCP support.

**Try it: [huggingface.co/spaces/GF-John/simple-jev](https://huggingface.co/spaces/GF-John/simple-jev)**

## Question types

One tool, `decide`, handles three types of question. You can mix them in a single call, and they share one reading of the input.

| Type | `criteria` | Answer |
|---|---|---|
| `choice` | Object with 2–255 options, each with a description or `null` | The most likely option, its confidence, and the probability of each option |
| `score` | List of 2–50 levels, lowest to highest | The average level counting from 0, which can be fractional, plus confidence and probabilities |
| `noul` | Optional descriptions of `true` and `false` | How true the statement is, from 0 to 1 |

Confidence values are not calibrated: 0.9 does not mean the answer is right 90% of the time. Test accuracy on your own task before relying on it.

## Use the Space

### Python

```python
import json
from gradio_client import Client

client = Client("GF-John/simple-jev", token="hf_...")  # your token, so your own quota applies
result = client.predict(
    text="I was charged twice this month. Please refund one payment.",
    questions=json.dumps({
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "Payments and refunds", "technical": None}},
        "urgency": {"type": "score", "instructions": "How urgent is this?",
                    "criteria": ["Low", "Medium", "High"]},
        "wants_refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    }),
    images=None,  # or a list: [handle_file("photo.jpg")], with handle_file from gradio_client
    model="google/gemma-4-12B-it",
    api_name="/decide",
)
print(result["summary"])
print(result["answers"]["team"]["choice"])
```

The result has `summary`, `model`, `answers`, `usage`, `timing` and `errors`. If there is a problem with the request, `errors` says what it is and `answers` is empty.

### MCP

Connect an MCP client to the address below. The tool is listed as `simple_jev_decide`, because Gradio adds the Space's name in front.

```json
{
  "mcpServers": {
    "simple-jev": {
      "url": "https://gf-john-simple-jev.hf.space/gradio_api/mcp/",
      "headers": {"Authorization": "Bearer hf_..."}
    }
  }
}
```

### Models

| Model | Size | First call: move to GPU | Notes |
|---|---|---|---|
| `google/gemma-4-12B-it` (default) | 24 GB | 7–12s | Best tested text accuracy of the three |
| `Qwen/Qwen3.5-4B` | 9 GB | 2–5s | Smallest and fastest to load |
| `Cloudflare/clef-flash` | 19 GB | about 7s | Built for classification; not benchmarked in this project |

Once a model is on the GPU, a short request takes about a second. It has to move again after a switch to another model, or when a call lands on a new GPU worker. GPU time, including the move, counts against the caller's ZeroGPU quota.

### Limits

- 32 questions and 8 images per call. Images are scaled down to 1,024 pixels on the longest side.
- 16,384 tokens per prompt. Longer input is rejected, not cut.
- 2 calls run at once and 8 can wait.

## How it works

Generating a JSON answer token by token is slow and can produce invalid output. Simple Jev reads the model's scores for the next token instead, looks only at the labels of the allowed answers, and builds the JSON itself. With Gemma and Qwen, the text shared by all questions is processed once and reused where possible. CLEF-Flash answers all questions in one pass with its own trained classification layer.

On the Space, all three models load into memory at startup, and only the requested one moves to the GPU. Everything else runs on the CPU, outside the caller's GPU quota.

## Repository layout

| Path | Contents |
|---|---|
| [`space/`](space/) | The Space: page, API, MCP tool and ZeroGPU handling |
| [`hf-server/`](hf-server/README.md) | The original HTTP server, which the Space builds on |
| [`common/`](common/README.md) | Request validation, prompt text and scoring |
| [`eval/`](eval/README.md) | Benchmarks and prompt-format search |
| [`RFDT/`](RFDT/README.md) | Fine-tuning a model for your own decisions |
| `scripts/deploy_space.py` | Collects the Space's files and uploads them |

## Development

Use Python 3.12 and run everything from the repository root.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e './hf-server[test]' -r space/requirements.txt spaces

# Space, server and shared-module tests: tiny random models, no weight downloads
python -m pytest -c hf-server/pyproject.toml common/tests hf-server/tests space/tests -q
```

`python space/app.py` runs the full app locally. It downloads about 52 GB of models, needs at least that much memory, and is only practical with an NVIDIA GPU.

### Deployment

Pushing to `hfs` deploys the Space through GitHub Actions whenever its files change. The Space gets only the files it needs and mirrors them exactly, so edits made directly on Hugging Face are lost at the next deployment. The workflow uses the repository secrets `HF_TOKEN`, `HF_USERNAME` and `SPACE_NAME`.

### Run the original HTTP server

The FastAPI server still works on its own hardware, with `POST /v1/classifier` and more model choices. The Space does not offer that endpoint. See the [server guide](hf-server/README.md), [API reference](hf-server/API_REFERENCE.md) and [image support](hf-server/VISION.md).

```bash
python hf-server/hf_server.py --model Qwen/Qwen3.5-0.8B --device cpu --dtype float32 \
  --classifier-prompt-policy baseline --max-model-len 4096 --max-batch-size 4 --max-batch-tokens 4096
```

## Changes from the original project

- Added the Space in `space/` and its deployment.
- Split the CLEF backend so that only the model pass needs a GPU.
- Removed the website and demos.

## License

Apache 2.0; see [LICENSE](LICENSE). Simple Jev is by [Featherless AI / Recursal AI](https://github.com/featherless-ai/simple-jev). The CLEF code in `hf-server/clef_native/` is by Cloudflare, also under Apache 2.0. Benchmarks in `eval/vendor/` have their own licenses.
