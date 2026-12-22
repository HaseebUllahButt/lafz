"""Run after prepare. Keep local training separate from the Drive copies."""

import json
import shutil
import time

from run import BASE, HERE, INPUT, INSTRUCT, WORK, fit, invoke, models, sha, valid


def preserve(path):
    if path.exists():
        path.rename(path.with_name(f"{path.name}.old-{time.time_ns()}"))


def matches(path, name, source):
    try:
        meta = json.loads((path / "lineage.json").read_text())
        return meta == {"stage": name, "parent": source} and valid(path)
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        return False


def stage(name, parent):
    source = sha(parent / "model.safetensors")
    local, saved = WORK / name, INPUT / name
    pending = INPUT / (name + ".pending")
    if matches(saved, name, source):
        print("Restored", saved, flush=True)
        return saved
    if not matches(pending, name, source):
        if not matches(local, name, source):
            preserve(local)
            fit(name, parent)
            (local / "lineage.json").write_text(
                json.dumps({"stage": name, "parent": source})
            )
        preserve(pending)
        shutil.copytree(local, pending)
    if not matches(pending, name, source):
        raise IOError(f"Backup failed for {name}. Run again before continuing.")
    preserve(saved)
    pending.rename(saved)
    print("Verified Drive backup", name, flush=True)
    return local if matches(local, name, source) else saved


def compare(arms):
    data = WORK / "data"
    test = json.loads((data / "exam.json").read_text())
    specs = []
    output = INPUT / "reviews" / str(time.time_ns())
    output.mkdir(exist_ok=False, parents=True)
    preserve(data / "replies")
    for name, model in arms.items():
        invoke("answer", f"{name}={model}", MAX_NEW="160")
        p = data / "replies" / (name + ".json")
        replies = json.loads(p.read_text())
        assert [r["id"] for r in replies] == [q["id"] for q in test]
        specs.append(f"{name}={p}")
        for file in (p, p.with_name("ppl.json")):
            shutil.copyfile(file, output / file.name)
            assert sha(file) == sha(output / file.name)
    invoke("paper", "build", *specs)
    for file in ("paper.md", "key.json"):
        shutil.copyfile(HERE / file, output / file)
        assert sha(HERE / file) == sha(output / file)
    print("Review folder", output, flush=True)


if __name__ == "__main__":
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU in Colab.")
    refs = models()
    reading = stage("reading", refs[BASE])
    two = stage("two_stage", reading)
    direct = stage("direct", refs[BASE])
    compare(
        dict(base=refs[BASE], instruct=refs[INSTRUCT], two_stage=two, direct=direct)
    )
