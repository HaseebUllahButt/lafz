"""Lafz v2 on Modal: the demo server (demo/app.py) on a GPU that sleeps when nobody is chatting.

    modal deploy deploy/modal_app.py      put it online (prints the URL)
    modal app stop lafz-v2                take it offline; it then costs nothing

The weights are copied from the Hugging Face repo into the image once, at build time, so a
sleeping server wakes in well under a minute. At most one GPU runs at a time, and it shuts
down after IDLE seconds without a request, so credits are only used while people chat.
"""
import os
from pathlib import Path

import modal

REPO = os.environ.get("LAFZ_REPO", "ahmedkhubaib7/lafz-v2")
GPU = os.environ.get("LAFZ_GPU", "L4,A10G,T4").split(",")  # the first one free; all run Lafz in fp16
IDLE = int(os.environ.get("LAFZ_IDLE", "300"))
# pages allowed to call the API from a browser (the static Space, and a local test page)
CORS = os.environ.get("LAFZ_CORS", "https://ahmedkhubaib7-lafz.static.hf.space,http://127.0.0.1:8000")
DEMO = Path(__file__).resolve().parent.parent / "demo"


def bake():
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"])


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.0", "transformers==5.15.1", "accelerate", "huggingface_hub", "hf_xet",
                 "fastapi", "uvicorn", "gradio==5.50.0", "regex", "python-dateutil",
                 "flash-linear-attention==0.6.2")
    .env({"HF_HOME": "/models", "GRADIO_ANALYTICS_ENABLED": "False", "TOKENIZERS_PARALLELISM": "false"})
    .run_function(bake)
    .env({"HF_HUB_OFFLINE": "1",
          "LAFZ_MODELS": f'[["Lafz v2", "{REPO}", "Qwen3.5-0.8B after Urdu reading and instruction tuning"]]',
          "LAFZ_BASE": "Qwen3.5-0.8B", "LAFZ_CORS": CORS, "SLOTS": "4"})
    .add_local_file(DEMO / "app.py", "/app/app.py")
    .add_local_file(DEMO / "ground.py", "/app/ground.py")
    .add_local_file(DEMO / "index.html", "/app/index.html")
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

    lafz.get(list(lafz.MODELS)[0])  # load the weights onto the GPU before the first reply
    return lafz.app
