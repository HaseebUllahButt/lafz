"""Lafz: a small bilingual (Urdu and English) chat demo for CS-417.

The main page (index.html) is a custom chat page. It streams replies from
/api/chat. The standard Gradio chat is at /gradio.

Each message goes through ground.route() first:
  about - questions about Lafz get a fixed, correct answer
  math  - plain arithmetic is computed exactly
  fact  - factual questions get a short Wikipedia passage, given to the model
          in the reading-comprehension format it learned in SFT
  chat  - everything else goes to the model as it is
Replies use greedy decoding, as in our evaluation. Grounded replies turn the
repetition penalty off, because that penalty also covers the prompt and makes
the model miscopy names and numbers from the passage.
"""
import base64
import json
import os
import re
from pathlib import Path
from threading import Event, Lock, Semaphore, Thread

import gradio as gr
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList,
                          TextIteratorStreamer)

import ground

# LAFZ_MODELS lists the models to offer as JSON [[name, repo or path, description, base], ...]; the first is
# the default. base, optional, is the model it was trained from, named in the answer about Lafz.
# Without it, the three models of the course demo are offered.
_models = json.loads(os.environ.get("LAFZ_MODELS", "null")) or [
    ["Lafz", os.environ.get("TWO_STAGE_REPO", "two-stage"), "Read Urdu first, then learned to chat"],
    ["Instructions only", os.environ.get("DIRECT_REPO", "direct"), "Learned to chat without the Urdu reading"],
    ["Qwen Instruct", os.environ.get("INSTRUCT_REPO", "Qwen/Qwen2.5-0.5B-Instruct"), "The original model, for comparison"],
]
MODELS = {m[0]: m[1] for m in _models}
BASES = {m[0]: (m[3] if len(m) > 3 else None) for m in _models}
ABOUT_MODELS = [[m[0], m[2]] for m in _models]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("THREADS", 0)) or max(1, os.cpu_count() or 1))  # set THREADS in containers
# Optional llama.cpp backends for CPU servers, e.g. LLAMA_LAFZ=http://127.0.0.1:8080 runs "Lafz"
# through llama-server with a GGUF file instead of PyTorch (several times faster on a CPU).
LLAMA = {name: os.environ.get("LLAMA_" + key) for name, key in
         (("Lafz", "LAFZ"), ("Instructions only", "DIRECT"), ("Qwen Instruct", "INSTRUCT"))}
loaded = {}
load_lock = Lock()
slots = Semaphore(int(os.environ.get("SLOTS", "2")))  # replies generated at the same time


def get(name):
    with load_lock:
        if name not in loaded:
            from transformers import AutoConfig, AutoModelForImageTextToText

            repo = MODELS[name]
            tok = AutoTokenizer.from_pretrained(repo)
            dtype = torch.float16 if DEVICE == "cuda" else torch.float32
            arch = (AutoConfig.from_pretrained(repo).architectures or [""])[0]
            cls = AutoModelForImageTextToText if "ConditionalGeneration" in arch else AutoModelForCausalLM  # Qwen3.5
            model = cls.from_pretrained(repo, torch_dtype=dtype).to(DEVICE).eval()
            end = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
            loaded[name] = (tok, model, end)
        return loaded[name]


def chatml(message):
    # One question per prompt and no system turn: the format used in SFT and evaluation.
    return f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"


class Stop(StoppingCriteria):
    """Ends generation when the reader goes away (Stop button, closed tab) or the model starts to loop."""

    def __init__(self, *events):
        self.events = [e for e in events if e is not None]

    def __call__(self, input_ids, scores, **kwargs):
        return any(e.is_set() for e in self.events)


SENTENCE_END = re.compile(r"(?<=[۔.!?؟\n])")


def torch_pieces(name, prompt, max_new, penalty, stop):
    tok, model, end = get(name)
    enc = tok(chatml(prompt), return_tensors="pt", add_special_tokens=False).to(DEVICE)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=120)
    args = dict(**enc, streamer=streamer, max_new_tokens=int(max_new), do_sample=False,
                repetition_penalty=penalty, eos_token_id=end, pad_token_id=end[1],
                stopping_criteria=StoppingCriteriaList([Stop(stop)]))
    Thread(target=model.generate, kwargs=args, daemon=True).start()
    yield from streamer


def llama_pieces(url, prompt, max_new, penalty, stop):
    """Stream from llama-server's /completion endpoint (server-sent events)."""
    import urllib.request

    body = json.dumps(dict(prompt=chatml(prompt), n_predict=int(max_new), temperature=0, top_k=1,
                           repeat_penalty=penalty, repeat_last_n=64, stop=["<|im_end|>", "<|endoftext|>"],
                           stream=True, cache_prompt=True)).encode()
    req = urllib.request.Request(url.rstrip("/") + "/completion", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:  # leaving the with-block closes the stream
        for line in r:
            if stop.is_set():
                return
            line = line.decode("utf-8", "replace").strip()
            if line.startswith("data:"):
                d = json.loads(line[5:])
                if d.get("content"):
                    yield d["content"]
                if d.get("stop"):
                    return


def generate(name, prompt, max_new=256, penalty=1.1, cancel=None):
    """Stream text from the model. Stops early when a sentence repeats or `cancel` is set."""
    stop = Event()  # this generation only
    watch = Thread(target=lambda: (cancel.wait(), stop.set()), daemon=True) if cancel else None
    if watch:
        watch.start()
    src = (llama_pieces(LLAMA[name], prompt, max_new, penalty, stop) if LLAMA.get(name)
           else torch_pieces(name, prompt, max_new, penalty, stop))
    text, seen, checked = "", set(), 0
    try:
        for piece in src:
            text += piece
            done = [x.strip() for x in SENTENCE_END.split(text)[:-1]]
            new, checked = done[checked:], len(done)  # only sentences finished since the last piece
            if any(len(x) > 8 and x in seen for x in new):  # the model is repeating itself: stop here
                break
            seen.update(new)
            yield piece
            if stop.is_set():
                break
    finally:
        stop.set()  # frees the CPU even when the client disconnects mid-reply
        src.close()


def respond(message, name, use_wiki=True, cancel=None):
    """Return (meta, iterator of text pieces) for one message."""
    r = ground.route(message, use_wiki=use_wiki, base=BASES.get(name))
    meta = dict(kind=r["kind"], sources=r.get("sources", []))
    if "reply" in r:
        return meta, iter([r["reply"]])
    if r["kind"] != "fact":
        return meta, generate(name, r["prompt"], cancel=cancel)

    # Read the first words before answering: if the model says the passage does
    # not help, answer the plain question instead (and show no source).
    head, it = "", generate(name, r["prompt"], max_new=160, penalty=1.0, cancel=cancel)
    for piece in it:
        head += piece
        if len(head) >= 40:
            break
    if ground.NOT_IN_TEXT.search(head):
        it.close()  # stops the grounded generation
        return dict(kind="chat", sources=[]), generate(name, message, cancel=cancel)

    def grounded():
        yield head
        yield from it

    return meta, grounded()


def chat(message, history, name, use_wiki):
    meta, pieces = respond(message, name, use_wiki)
    reply = ""
    for piece in pieces:
        reply += piece
        yield reply
    if meta["sources"]:
        links = ", ".join(f"[{s['title']}]({s['url']})" for s in meta["sources"])
        yield reply + f"\n\n*Source: {links}*"


EXAMPLES = [
    ["Translate into English: مجھے چائے بہت پسند ہے۔"],
    ["کے ٹو کی بلندی کتنی ہے؟"],
    ["Give three tips for studying for an exam."],
    ["Who wrote the national anthem of Pakistan?"],
]

with gr.Blocks(title="Lafz (Gradio view)") as demo:
    gr.Markdown("# Lafz\nA small Urdu and English assistant. CS-417, NUST. It is a small model, so check facts. "
                "[Back to the main page](../)")
    name = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Model")
    wiki = gr.Checkbox(value=True, label="Look up facts on Wikipedia")
    gr.ChatInterface(chat, type="messages", additional_inputs=[name, wiki], examples=EXAMPLES,
                     chatbot=gr.Chatbot(type="messages", height=460))

app = FastAPI()
if os.environ.get("LAFZ_CORS"):  # pages on other sites allowed to call /api, e.g. a static Hugging Face Space
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(CORSMiddleware, allow_origins=os.environ["LAFZ_CORS"].split(","), allow_methods=["GET", "POST"],
                       allow_headers=["content-type"], expose_headers=["X-Lafz-Meta"])
PAGE =(Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


REPORT = Path(__file__).parent / "report.pdf"
if not REPORT.exists():  # running from the repository
    REPORT = Path(__file__).parent.parent / "report" / "lafz.pdf"


@app.get("/report.pdf")
def report():
    if not REPORT.exists():  # a deployment without the PDF: send readers to the repository's copy
        return RedirectResponse("https://github.com/HaseebUllahButt/lafz/blob/main/report/report.pdf")
    return FileResponse(REPORT, media_type="application/pdf", filename="lafz-report.pdf",
                        content_disposition_type="inline")


@app.get("/api/models")
def models():
    return ABOUT_MODELS


@app.get("/api/health")
def health():
    return dict(ok=True, loaded=list(loaded), device=DEVICE)


@app.post("/api/chat")
def api_chat(body: dict):
    message = str(body.get("message", ""))[:2000]
    name = body.get("model") if body.get("model") in MODELS else list(MODELS)[0]
    use_wiki = body.get("wiki", True) is not False
    # Each question is answered on its own, as in our evaluation. With earlier
    # turns in the prompt, the 0.5B model often repeats its last answer.
    if not message.strip():
        return JSONResponse({"error": "empty"}, status_code=400)
    if not slots.acquire(timeout=60):
        return JSONResponse({"error": "busy"}, status_code=429)
    cancel = Event()
    try:
        meta, pieces = respond(message, name, use_wiki, cancel)
    except Exception:
        slots.release()
        raise

    def run():
        try:
            yield from pieces
        finally:
            cancel.set()  # the reader left or the reply ended: stop the model
            slots.release()

    # Headers must be ASCII, so the route and its sources travel as base64 JSON.
    info = base64.b64encode(json.dumps(meta, ensure_ascii=False).encode()).decode()
    return StreamingResponse(run(), media_type="text/plain; charset=utf-8",
                             headers={"X-Lafz-Meta": info, "Cache-Control": "no-store"})


app = gr.mount_gradio_app(app, demo.queue(default_concurrency_limit=2), path="/gradio")

if __name__ == "__main__":
    Thread(target=get, args=(list(MODELS)[0],), daemon=True).start()  # load Lafz before the first visitor
    uvicorn.run(app, host=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
