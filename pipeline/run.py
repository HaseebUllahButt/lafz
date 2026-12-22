"""Single-GPU training and evaluation for a private Colab notebook."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
INPUT = Path(os.environ["CS417_INPUT"])
BASE = "Qwen/Qwen2.5-0.5B"
INSTRUCT = BASE + "-Instruct"
REVISIONS = {
    BASE: (
        "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
    ),
    INSTRUCT: (
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    ),
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    ref = json.loads((HERE / "expected.json").read_text())
    data = WORK / "data"
    data.mkdir(exist_ok=True)
    candidates = [
        p.parent
        for p in INPUT.rglob("cs417-manifest.json")
        if sha(p) == sha(HERE / "expected.json")
    ]
    if not candidates:
        archives = list(INPUT.rglob("CS417-Inputs.zip"))
        if not archives:
            raise FileNotFoundError("Attach the private CS417-Inputs dataset.")
        with zipfile.ZipFile(archives[0]) as z:
            for name in ref["files"]:
                z.extract(name, data)
        source = data
    else:
        source = candidates[0]
    for name, hashval in ref["files"].items():
        assert sha(source / name) == hashval, name
        if source != data:
            shutil.copyfile(source / name, data / name)
    with np.load(data / "reading.npz", allow_pickle=False) as z:
        blocks = z["blocks"]
        assert blocks.shape == (9774, 1025) and blocks.dtype == np.uint32
        np.save(data / "cpt_train.npy", blocks)
    for name, n in [("train", 36719), ("dev", 600)]:
        with (data / f"sft_{name}.jsonl").open() as f:
            assert sum(1 for _ in f) == n
    assert len(json.loads((data / "exam.json").read_text())) == 60
    print("Verified reading blocks, lessons and test prompts.", flush=True)


def fingerprint():
    return hashlib.sha256(
        "".join(
            sha(HERE / f) for f in ["expected.json", "train.py", "answer.py", "run.py"]
        ).encode()
    ).hexdigest()


def valid(p):
    manifest = p / "complete.json"
    if not manifest.is_file():
        return False
    d = json.loads(manifest.read_text())
    if d["run"] != fingerprint():
        return False
    required = {"model.safetensors", "config.json", "train_log.json", "tokenizer.json"}
    return required <= set(d["files"]) and all(
        Path(k).name == k and (p / k).is_file() and sha(p / k) == v
        for k, v in d["files"].items()
    )


def invoke(script, *args, **kw):
    subprocess.run(
        [sys.executable, "-u", str(HERE / (script + ".py")), *map(str, args)],
        cwd=WORK / "data",
        check=True,
        env=dict(os.environ, **kw),
    )


def fit(name, source):
    folder = WORK / name
    if folder.exists():
        raise RuntimeError(
            f"Unverified output at {folder}. Start a clean run or preserve it elsewhere first."
        )
    folder.mkdir()
    if name == "reading":
        invoke(
            "train", "cpt", source, folder, MICRO="4", ACCUM="8", LR="4e-5", SEED="417"
        )
    else:
        invoke(
            "train",
            "sft",
            source,
            folder,
            LR="2e-5",
            EPOCHS="3",
            MAXTOK="6144",
            ACCUM="4",
            SEED="417",
        )
    files = {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
    (folder / "complete.json").write_text(
        json.dumps(dict(run=fingerprint(), files=files), indent=2)
    )
    assert valid(folder)
    print("Verified weights", name, flush=True)
    return folder


def models():
    from huggingface_hub import snapshot_download

    local = {}
    for repo, (revision, digest) in REVISIONS.items():
        p = Path(
            snapshot_download(
                repo,
                revision=revision,
                allow_patterns=[
                    "config.json",
                    "generation_config.json",
                    "model.safetensors",
                    "tokenizer*.json",
                    "vocab.json",
                    "merges.txt",
                ],
            )
        )
        assert sha(p / "model.safetensors") == digest
        local[repo] = p
    return local


if __name__ == "__main__" and sys.argv[1:] == ["prepare"]:
    prepare()
