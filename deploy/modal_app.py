"""Lafz on Modal: the demo server (demo/app.py) with v1 and v2 on a GPU that sleeps when nobody is chatting.

    modal deploy deploy/modal_app.py      put it online (prints the URL)
    modal app stop lafz-v2                take it offline; it then costs nothing

The weights are copied from the Hugging Face repos into the image once, at build time, so a
sleeping server wakes in well under a minute. At most one GPU runs at a time, and it shuts
down after IDLE seconds without a request, so credits are only used while people chat.
"""
import json
import os
from pathlib import Path

import modal

# [name, Hugging Face repo, description, base model]; the first is the page's default.
MODELS = [
    ["Lafz v2", os.environ.get("LAFZ_V2_REPO", "ahmedkhubaib7/lafz-v2"),
     "Qwen3.5-0.8B, open data and verified facts", "Qwen3.5-0.8B"],
    ["Lafz v1", os.environ.get("LAFZ_V1_REPO", "ahmedkhubaib7/lafz-v1"),
     "Qwen2.5-0.5B, the course submission", "Qwen2.5-0.5B"],
]
GPU = os.environ.get("LAFZ_GPU", "L4,A10G,T4").split(",")  # the first one free; all run Lafz in fp16
IDLE = int(os.environ.get("LAFZ_IDLE", "300"))
# pages allowed to call the API from a browser (the static Space, and a local test page)
CORS = os.environ.get("LAFZ_CORS", "https://ahmedkhubaib7-lafz.static.hf.space,http://127.0.0.1:8000")
ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"


def bake():
    from huggingface_hub import snapshot_download

    for _, repo, _, _ in MODELS:
        snapshot_download(repo, allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"])


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.0", "transformers==5.15.1", "accelerate", "huggingface_hub", "hf_xet",
                 "fastapi", "uvicorn", "gradio==5.50.0", "regex", "python-dateutil",
                 "flash-linear-attention==0.6.2")
    .env({"HF_HOME": "/models", "GRADIO_ANALYTICS_ENABLED": "False", "TOKENIZERS_PARALLELISM": "false"})
    .run_function(bake)
    .env({"HF_HUB_OFFLINE": "1",
          "LAFZ_MODELS": json.dumps(MODELS), "LAFZ_CORS": CORS, "SLOTS": "4"})
    .add_local_file(DEMO / "app.py", "/app/app.py")
    .add_local_file(DEMO / "ground.py", "/app/ground.py")
    .add_local_file(DEMO / "index.html", "/app/index.html")
    .add_local_file(ROOT / "report" / "lafz.pdf", "/app/report.pdf")
)

app = modal.App("lafz-v2")


@app.function(image=image, gpu=GPU, scaledown_window=IDLE, max_containers=1, timeout=600)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def web():
    import sys

    sys.path.insert(0, "/app")
    os.chdir("/app")
    import app as lafz

    for name in lafz.MODELS:  # load both models onto the GPU before the first reply (about 3 GB in fp16)
        lafz.get(name)
    return lafz.app
