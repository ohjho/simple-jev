"""Simple Jev on ZeroGPU: a Gradio app, API and MCP server for the `decide` tool."""
import spaces  # noqa: F401 - must be imported before torch

import base64
import io
import json
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps
from pydantic import ValidationError

from gradio_mcp_listfiles_patch import apply_if_needed as patch_mcp_file_lists
from inference import CONCURRENCY, DEFAULT_MODEL, MODELS, TIMING, load_services

from common import ClassifierRequest

MAX_IMAGES = 8
MAX_IMAGE_SIDE = 1024
MAX_IMAGE_PIXELS = 50_000_000
QUEUE_SIZE = 8

EXAMPLE_TEXT = "I was charged twice for my subscription this month. Please refund one of the payments today."
EXAMPLE_QUESTIONS = json.dumps({
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this message?",
        "criteria": {"billing": "Payments, invoices and refunds", "technical": "Bugs and outages", "sales": None},
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this message?",
        "criteria": ["Not urgent", "Should be handled this week", "Needs attention today"],
    },
    "wants_refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
}, indent=2)

SERVICES = load_services()


def _image_url(path):
    """Turn an uploaded image into a bounded JPEG data URL."""
    name = Path(path).name
    try:
        with Image.open(path) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"{name}: images can have at most {MAX_IMAGE_PIXELS:,} pixels")
            image = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"{name}: not a readable image") from error
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _build_request(text, questions, images, model):
    if model not in MODELS:
        raise ValueError(f"model must be one of: {', '.join(MODELS)}")
    if not questions:
        raise ValueError("Provide at least one question")
    if isinstance(questions, str):
        try:
            questions = json.loads(questions)
        except json.JSONDecodeError as error:
            raise ValueError(f"questions is not valid JSON: {error}") from error
    text, images = text or "", images or []
    if not text.strip() and not images:
        raise ValueError("Provide text, images, or both")
    if len(images) > MAX_IMAGES:
        raise ValueError(f"At most {MAX_IMAGES} images are allowed, got {len(images)}")
    request = {"model": model, "questions": questions}
    if images:
        blocks = [{"type": "image_url", "image_url": {"url": _image_url(path)}} for path in images]
        if text.strip():
            blocks.append({"type": "text", "text": text})
        request["messages"] = [{"role": "user", "content": blocks}]
    else:
        request["state"] = text
    return ClassifierRequest.model_validate(request)


def _describe(answer):
    if answer["type"] == "choice":
        return answer["choice"]
    if answer["type"] == "score":
        return f"{answer['score']:.2f} (scale 0-{len(answer['legend']) - 1})"
    return f"{answer['noul']:.2f} (0 = false, 1 = true)"


async def decide(
    text: str, questions: str, images: list[str] | None = None, model: str = DEFAULT_MODEL,
) -> dict:
    """Answer structured questions about a text, about images, or about both, using an open model.

    Use it to classify, route, rate or check content. The model never writes free text: it scores the
    allowed answers to each question, so every answer is one of the options you define. Ask related
    questions together in one call, because they share a single reading of the input. There are three
    question types. "choice" picks one option from a list. "score" rates the input on an ordered scale.
    "noul" judges how true a statement is. The "questions" argument is a JSON object, passed as a string,
    that maps an ID you choose to a question with "type", "instructions" and "criteria". For "choice",
    "criteria" is an object with 2 to 255 entries, mapping each option to a description or null. For
    "score", "criteria" is a list of 2 to 50 level descriptions, from lowest to highest. For "noul",
    "criteria" can be left out. Example:
    {"team": {"type": "choice", "instructions": "Which team should handle this?", "criteria": {"billing":
    "Payments and refunds", "technical": null}}, "urgency": {"type": "score", "instructions": "How urgent
    is it?", "criteria": ["Low", "Medium", "High"]}, "wants_refund": {"type": "noul", "instructions": "Is
    the customer asking for a refund?"}}.
    The result is a JSON object with "summary" (one readable line), "model", "answers", "usage" (token
    counts), "timing" (seconds spent on the GPU) and "errors" (a list of problems with the request; when it
    is not empty, "answers" is empty). "answers" has one entry per question ID. A "choice" answer has
    "choice", "confidence" and "probabilities". A "score" answer has "score" (the average level counting
    from 0, which can be fractional), "confidence", "probabilities" and "legend". A "noul" answer has "noul",
    from 0 for false to 1 for true. Confidence values are not calibrated probabilities of being correct.

    Args:
        text: The text to judge. Can be empty when images are given.
        questions: JSON object, as a string, mapping each question ID to its "type", "instructions" and "criteria"; at most 32 questions.
        images: Up to 8 images to judge, together with the text if there is any. Large images are scaled down to 1024 pixels on the longest side.
        model: "google/gemma-4-12B-it" (default, best tested text accuracy), "Qwen/Qwen3.5-4B" (smallest and fastest), or "Cloudflare/clef-flash" (built for classification).
    """
    result = {"summary": "", "model": model, "answers": {}, "usage": None, "timing": None, "errors": []}
    try:
        request = _build_request(text, questions, images, model)
        response = await SERVICES[model].classify(request)
    except ValidationError as error:
        result["errors"] = [f"{'.'.join(map(str, item['loc'])) or 'request'}: {item['msg']}" for item in error.errors()]
    except ValueError as error:
        result["errors"] = [str(error)]
    if result["errors"]:
        result["summary"] = "The request could not be answered; see errors"
        return result
    result.update(answers=response["answers"], usage=response["usage"], timing=TIMING.get())
    result["summary"] = "; ".join(f"{key}: {_describe(answer)}" for key, answer in result["answers"].items())
    return result


def _table(result):
    """UI only: one row per answer."""
    return [[key, answer["type"], _describe(answer), round(answer["confidence"], 3) if "confidence" in answer else None]
            for key, answer in ((result or {}).get("answers") or {}).items()]


with gr.Blocks(title="Simple Jev") as demo:
    gr.Markdown(
        "# Simple Jev\n"
        "Ask structured questions about text or images. The model picks from the answers you allow instead of "
        "writing free text. Also available as an API (`/decide`) and as an MCP tool (`simple_jev_decide`).\n\n"
        "The first call to a model takes a few extra seconds while it moves to the GPU."
    )
    with gr.Row():
        with gr.Column():
            text_in = gr.Textbox(label="Text", lines=5)
            images_in = gr.File(label="Images (optional)", file_count="multiple", file_types=["image"], type="filepath")
            questions_in = gr.Code(language="json", label="Questions (JSON)")
            model_in = gr.Radio(list(MODELS), value=DEFAULT_MODEL, label="Model")
            button = gr.Button("Decide", variant="primary")
        with gr.Column():
            table_out = gr.Dataframe(headers=["Question", "Type", "Answer", "Confidence"], label="Answers",
                                     interactive=False)
            result_out = gr.JSON(label="Full result")
    # Each call uses its own ZeroGPU worker, so the limit is the GPU pool and the caller's quota.
    button.click(decide, [text_in, questions_in, images_in, model_in], result_out, api_name="decide",
                 concurrency_limit=CONCURRENCY)
    result_out.change(_table, result_out, table_out, api_name=False)
    # Fill in the example when the page opens. As component defaults, these values would become the
    # tool's defaults, and an agent that left out "text" would get the example judged instead.
    demo.load(lambda: (EXAMPLE_TEXT, EXAMPLE_QUESTIONS), None, [text_in, questions_in], api_name=False)

# Without an explicit size, ZeroGPU lets only one request wait.
demo.queue(max_size=QUEUE_SIZE)
patch_mcp_file_lists(demo, "decide")

if __name__ == "__main__":
    demo.launch(mcp_server=True, app_kwargs={"docs_url": "/docs"})
