"""Lafz: a small bilingual (Urdu and English) chat demo for CS-417.

The main page (index.html) is a custom chat page. It streams replies from
/api/chat. The standard Gradio chat is at /gradio. Both use the same chat
format and greedy decoding (repetition penalty 1.1) as our evaluation, so the
demo shows what we measured.
"""
import os
from pathlib import Path
from threading import Lock, Semaphore, Thread

import gradio as gr
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODELS = {
    "Lafz": os.environ.get("TWO_STAGE_REPO", "two-stage"),
    "Instructions only": os.environ.get("DIRECT_REPO", "direct"),
    "Qwen Instruct": "Qwen/Qwen2.5-0.5B-Instruct",
}
END = [151645, 151643]  # <|im_end|> and <|endoftext|>
torch.set_num_threads(max(1, os.cpu_count() or 1))
loaded = {}
load_lock = Lock()
slots = Semaphore(2)  # at most two replies at a time on the CPU


def get(name):
    with load_lock:
        return _load(name)


def _load(name):
    if name not in loaded:
        repo = MODELS[name]
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).eval()
        loaded[name] = (tok, model)
    return loaded[name]


def prompt(history, message):
    # ChatML, as in training. Only the last few turns fit a 0.5B model well.
    text = ""
    for turn in history[-6:]:
        text += f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n"
    return text + f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"


def stream(message, history, name, max_new=192):
    tok, model = get(name)
    enc = tok(prompt(history, message), return_tensors="pt", add_special_tokens=False)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    args = dict(**enc, streamer=streamer, max_new_tokens=int(max_new), do_sample=False,
                repetition_penalty=1.1, eos_token_id=END, pad_token_id=151643)
    Thread(target=model.generate, kwargs=args, daemon=True).start()
    yield from streamer


def chat(message, history, name, max_new):
    reply = ""
    for piece in stream(message, history, name, max_new):
        reply += piece
        yield reply


EXAMPLES = [
    ["Translate into English: مجھے چائے بہت پسند ہے۔"],
    ["Give three tips for studying for an exam."],
    ["Explain in simple English why the sky looks blue."],
    ["Translate into Urdu: Thank you for your help."],
]

with gr.Blocks(title="Lafz (Gradio view)") as demo:
    gr.Markdown("# Lafz\nA 0.5B Urdu and English assistant. CS-417, NUST. It is a small model, so check facts. "
                "[Back to the main page](../)")
    name = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Model")
    gr.ChatInterface(chat, type="messages", additional_inputs=[name, gr.State(192)], examples=EXAMPLES,
                     chatbot=gr.Chatbot(type="messages", height=460))

app = FastAPI()
PAGE = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


REPORT = Path(__file__).parent / "report.pdf"
if not REPORT.exists():  # running from the repository
    REPORT = Path(__file__).parent.parent / "report" / "report.pdf"


@app.get("/report.pdf")
def report():
    return FileResponse(REPORT, media_type="application/pdf", filename="lafz-report.pdf",
                        content_disposition_type="inline")


@app.post("/api/chat")
def api_chat(body: dict):
    message = str(body.get("message", ""))[:2000]
    name = body.get("model") if body.get("model") in MODELS else list(MODELS)[0]
    # Each question is answered on its own, as in our evaluation. With earlier
    # turns in the prompt, the 0.5B model often repeats its last answer.
    history = []
    if not message.strip():
        return JSONResponse({"error": "empty"}, status_code=400)
    if not slots.acquire(timeout=60):
        return JSONResponse({"error": "busy"}, status_code=429)

    def run():
        try:
            yield from stream(message, history, name)
        finally:
            slots.release()

    return StreamingResponse(run(), media_type="text/plain; charset=utf-8")


app = gr.mount_gradio_app(app, demo.queue(default_concurrency_limit=2), path="/gradio")

if __name__ == "__main__":
    Thread(target=get, args=(list(MODELS)[0],), daemon=True).start()  # load Lafz before the first visitor
    uvicorn.run(app, host=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
