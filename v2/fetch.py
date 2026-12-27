"""Download everything Lafz v2 trains and evaluates on (about 2.5 GB).

python v2/fetch.py [--data C:/Users/pc/lafz-data] [--web-docs 120000]

Only open data, each with its licence recorded in v2/SOURCES.md. Large files are
read in part: FineWeb-2 Urdu is 4.8 GB, so we read just enough row groups over HTTP.
"""
import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download, snapshot_download

BASE = os.environ.get("LAFZ_BASE_MODEL", "Qwen/Qwen3.5-0.8B-Base")  # Qwen/Qwen2.5-0.5B for the 0.5B build
FILES = [  # (repo, file, local name)
    ("wikimedia/wikipedia", "20231101.ur/train-00000-of-00001.parquet", "ur_wikipedia.parquet"),
    ("qmmughal/urdu-open-literature", "data/all/train-00000-of-00001.parquet", "ur_literature.parquet"),
    ("large-traversaal/urdu-instruct", "data/train-00000-of-00001.parquet", "traversaal_train.parquet"),
    ("large-traversaal/urdu-instruct", "data/test-00000-of-00001.parquet", "traversaal_test.parquet"),
    ("uqa/UQA", "data/train-00000-of-00001-bac007e8ca719235.parquet", "uqa_train.parquet"),
    ("uqa/UQA", "data/validation-00000-of-00001-cf8a6960dcbb53ee.parquet", "uqa_val.parquet"),
    ("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet", "aya_train.parquet"),
    ("csebuetnlp/xlsum", "data/urdu_XLSum_v2.0.tar.bz2", "xlsum_urdu.tar.bz2"),
    ("HuggingFaceTB/smol-smoltalk", "data/train-00000-of-00004.parquet", "smoltalk_0.parquet"),
    ("MBZUAI/UrduMMLU", "urdummlu.json", "urdummlu.json"),
    ("facebook/belebele", "data/urd_Arab.jsonl", "belebele_urd_Arab.jsonl"),
    ("facebook/belebele", "data/urd_Latn.jsonl", "belebele_urd_Latn.jsonl"),
    ("HuggingFaceFW/fineweb-2", "data/urd_Arab/test/000_00000.parquet", "fineweb2_ur_test.parquet"),
]


def web_docs(out, n):
    """The first n documents of FineWeb-2 Urdu train, read row group by row group over HTTP."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if out.exists():
        print("have", out.name)
        return
    fs = HfFileSystem()
    path = "datasets/HuggingFaceFW/fineweb-2/data/urd_Arab/train/000_00000.parquet"
    with fs.open(path, "rb", block_size=8 * 2**20) as f:
        pf = pq.ParquetFile(f)
        tables, got = [], 0
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["text", "id", "url"])
            tables.append(t)
            got += t.num_rows
            print(f"  fineweb-2 row group {g}: {got} docs", flush=True)
            if got >= n:
                break
    pq.write_table(pa.concat_tables(tables).slice(0, n), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("LAFZ_DATA", str(Path(__file__).resolve().parents[2] / "lafz-data")))
    ap.add_argument("--web-docs", type=int, default=120000)
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()
    raw = Path(args.data) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for repo, name, local in FILES:
        dest = raw / local
        if dest.exists():
            print("have", local)
            continue
        print("get", repo, name, flush=True)
        p = hf_hub_download(repo, name, repo_type="dataset")
        os.link(p, dest) if Path(p).drive == dest.drive else dest.write_bytes(Path(p).read_bytes())
    web_docs(raw / "fineweb2_ur_train_head.parquet", args.web_docs)
    if not args.skip_model:
        print("get", BASE, flush=True)
        path = snapshot_download(BASE, allow_patterns=["*.json", "*.txt", "*.safetensors", "LICENSE"])
        (Path(args.data) / "base_path.txt").write_text(path)
    manifest = {p.name: p.stat().st_size for p in sorted(raw.iterdir())}
    (Path(args.data) / "raw_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
