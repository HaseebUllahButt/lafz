"""Lafz on Hugging Face: the chat page and the models in one free ZeroGPU Space.

deploy/build_space.py puts this file next to demo/index.html and demo/ground.py. The
chat page is at / and a standard Gradio chat is at /gradio.
The page talks to the "chat" endpoint with Gradio's browser client, because that
client passes on the visitor's ZeroGPU quota. Hugging Face lends a GPU only while
generate() runs; the Wikipedia lookup, sums and fixed answers use no GPU time.
A visitor who has no GPU runs left today is answered on the Space's CPU, which is slower.
"""
import json
import os
import re
from pathlib import Path
from threading import Event, Lock, Semaphore, Thread

import spaces  # must be imported before torch
import gradio as gr
import torch
from fastapi.responses import FileResponse, HTMLResponse
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                          StoppingCriteriaList, TextIteratorStreamer)

import ground
from spaces.zero import ZeroGPUMiddleware

HERE = Path(__file__).parent
MODELS = json.loads(os.environ.get("LAFZ_MODELS", "null")) or [
    ["Lafz v2", "ahmedkhubaib7/lafz-v2", "Qwen3.5-0.8B, open data and verified facts", "Qwen3.5-0.8B"],
    ["Lafz v1", "ahmedkhubaib7/lafz-v1", "Qwen2.5-0.5B, the course submission", "Qwen2.5-0.5B"],
    ["Qwen Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "The official Qwen2.5-0.5B, for comparison", None],
]  # name, repo, description, and for Lafz the model it was trained from
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SENTENCE_END = re.compile(r"(?<=[۔.!?؟\n])")


def load(repo, device):
    tok = AutoTokenizer.from_pretrained(repo)
    arch = (AutoConfig.from_pretrained(repo).architectures or [""])[0]
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in arch else AutoModelForCausalLM  # Qwen3.5
    model = cls.from_pretrained(repo, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    return tok, model, [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]


REPOS, BASES = {m[0]: m[1] for m in MODELS}, {m[0]: m[3] for m in MODELS}
LOADED = {(name, DEVICE): load(repo, DEVICE) for name, repo in REPOS.items()}  # ZeroGPU wants this at start-up
cpu_lock, cpu_slots = Lock(), Semaphore(2)
torch.set_num_threads(max(1, int(os.environ.get("CPU_CORES") or os.cpu_count() or 2) // 2))  # two replies at a time


def get(name, device):
    with cpu_lock:
        if (name, device) not in LOADED:  # a CPU copy, made the first time it is needed
            LOADED[name, device] = load(REPOS[name], device)
        return LOADED[name, device]


def pieces(name, device, prompt, max_new, penalty, max_time):
    """Stream one greedy reply, in the prompt format of SFT and evaluation. Stop when a sentence repeats."""
    tok, model, end = get(name, device)
    enc = tok(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt",
              add_special_tokens=False).to(device)
    stop = Event()
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=60)
    Thread(target=model.generate, daemon=True, kwargs=dict(
        **enc, streamer=streamer, max_new_tokens=max_new, max_time=max_time, do_sample=False, repetition_penalty=penalty,
        eos_token_id=end, pad_token_id=end[1], stopping_criteria=StoppingCriteriaList([lambda ids, scores, **_: torch.full(
            (ids.shape[0],), stop.is_set(), device=ids.device, dtype=torch.bool)]))).start()
    text, seen, checked = "", set(), 0
    try:
        for piece in streamer:
            text += piece
            done = [x.strip() for x in SENTENCE_END.split(text)[:-1]]
            new, checked = done[checked:], len(done)
            if any(len(x) > 8 and x in seen for x in new):
                return
            seen.update(new)
            yield piece
    finally:
        stop.set()  # the reply ended early or the reader left: stop the model


def replies(name, device, message, passage_prompt, max_time):
    """Yield (reply so far, whether it was read from the passage)."""
    if passage_prompt:
        # No repetition penalty here: it covers the prompt too, so names and numbers would be copied wrongly.
        text, shown = "", False
        for piece in pieces(name, device, passage_prompt, 160, 1.0, max_time):
            text += piece
            if not shown and len(text) < 40:
                continue
            if not shown and ground.NOT_IN_TEXT.search(text):
                break
            shown = True
            yield text, True
        if not shown and text.strip() and not ground.NOT_IN_TEXT.search(text):  # a reply under 40 characters
            shown = True
            yield text, True
        if shown:
            return
    text = ""
    for piece in pieces(name, device, message, 256, 1.1, max_time):
        text += piece
        yield text, False


@spaces.GPU(duration=20)
def on_gpu(name, message, passage_prompt):
    yield from replies(name, DEVICE, message, passage_prompt, 15)


def generate(name, message, passage_prompt=None):
    started = False
    try:
        for reply in on_gpu(name, message, passage_prompt):
            started = True
            yield reply
        return
    except Exception as e:  # from ZeroGPU: no runs left for this visitor, or no GPU free
        if started:
            raise
        print("answering on the CPU:", repr(e), flush=True)
    with cpu_slots:
        yield from replies(name, "cpu", message, passage_prompt, 90)


app = gr.Server(title="Lafz")


@app.api(name="chat", concurrency_limit=4, stream_every=0.1)
def chat(message: str, model: str = MODELS[0][0], wiki: bool = True) -> dict:
    """Answer one message. Each yield holds the whole reply so far, its kind and its sources."""
    message = str(message)[:2000].strip()
    if not message:
        raise gr.Error("Write a message first.")
    name = model if model in REPOS else MODELS[0][0]
    r = ground.route(message, use_wiki=wiki, base=BASES[name])
    if r["kind"] == "about" and not BASES[name]:  # the fixed answer is about Lafz: let Qwen speak for itself
        r = dict(kind="chat", prompt=message)
    if "reply" in r:
        yield dict(text=r["reply"], kind=r["kind"], sources=[])
        return
    for text, grounded in generate(name, message, r["prompt"] if r["kind"] == "fact" else None):
        yield dict(text=text, kind="fact" if grounded else "chat", sources=r["sources"] if grounded else [])


@app.get("/", response_class=HTMLResponse)
def home():
    return (HERE / "index.html").read_text(encoding="utf-8")


@app.get("/api/models")
def models():
    return [[m[0], m[2]] for m in MODELS]


@app.get("/report.pdf")
def report():
    return FileResponse(HERE / "report.pdf", media_type="application/pdf", content_disposition_type="inline")


@app.get("/lafz-results.xlsx")
def results():
    return FileResponse(HERE / "lafz-results.xlsx", filename="lafz-results.xlsx")


def gradio_chat(message, history, model, wiki):
    for r in chat(message, model, wiki):
        links = ", ".join(f"[{s['title']}]({s['url']})" for s in r["sources"])
        yield r["text"] + (f"\n\n*From Wikipedia: {links}*" if links else "")


with gr.Blocks(title="Lafz (Gradio)") as blocks:
    gr.Markdown("# Lafz\nA small Urdu and English assistant. CS-417, NUST. [Main page](/)")
    pick = gr.Radio(list(REPOS), value=MODELS[0][0], label="Model")
    look = gr.Checkbox(value=True, label="Look up facts on Wikipedia")
    gr.ChatInterface(gradio_chat, additional_inputs=[pick, look])
app.add_middleware(ZeroGPUMiddleware, skip_zerogpu_startup=True)  # launch() reports the start to ZeroGPU; mounting would do it twice
app = gr.mount_gradio_app(app, blocks, path="/gradio", ssr_mode=False)  # Gradio's Node server would take port 7860

if __name__ == "__main__":
    # launch() replaces the lifespan, and with it the start of the mounted chat's queue, unless it is passed on
    app.launch(show_error=True, app_kwargs={"lifespan": app.router.lifespan_context})
