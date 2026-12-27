"""Collect the files of the Lafz Hugging Face Space (page, server and models' settings) in one folder.

    python deploy/build_space.py [--out DIR]
    python deploy/build_space.py --space https://NAME.hf.space --out DIR   (page and files only, for another web host)
    hf upload Haseeb9009/lafz DIR . --repo-type space

The Space runs on ZeroGPU (Settings > Hardware). The report comes from
report/lafz.pdf and the results workbook from results/lafz-results.xlsx (written by results/make_sheet.py).
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["space/app.py", "space/README.md", "space/requirements.txt", "demo/ground.py"]
CHANGES = [  # in demo/index.html
    ('<meta name="lafz-api" content="">', '<meta name="lafz-api" content="gradio">'),
    ("https://docs.google.com/spreadsheets/d/1qagSnall2eJjlugQXoZPsA36MEnRl4mujmEKhIBg0Io", "lafz-results.xlsx"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "lafz-data" / "release" / "space"))
    ap.add_argument("--space", default="", help="leave out the server; the page then uses the models of this Space")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    page = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    for old, new in CHANGES:
        if page.count(old) != 1:
            raise SystemExit(f"demo/index.html changed, cannot find: {old[:60]}")
        page = page.replace(old, new)
    if a.space:
        page = page.replace('content="gradio"', f'content="gradio {a.space.rstrip("/")}"')
    (out / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(ROOT / "report" / "lafz.pdf", out / "report.pdf")
    shutil.copy(ROOT / "results" / "lafz-results.xlsx", out)
    if a.space:
        return print("wrote", out)
    for f in FILES:
        shutil.copy(ROOT / f, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
