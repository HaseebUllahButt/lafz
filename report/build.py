"""Build report.pdf from report.md: python report/build.py (needs the markdown package and Chromium)."""
import re
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
text = (HERE / "report.md").read_text()
meta, body = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S).groups()
info = dict(re.findall(r'(\w+): "(.*)"', meta))
html = markdown.markdown(body, extensions=["tables"])
html = html.replace('src="../results/figures/ablation.png"', 'class="half" src="../results/figures/ablation.png"')
page = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 17mm; }}
body {{ font-family: "Liberation Serif", "Times New Roman", "Noto Nastaliq Urdu", serif; font-size: 10.5pt; line-height: 1.32; color: #111; }}
h1 {{ font-size: 16pt; margin: 0 0 2pt; text-align: center; }}
.sub {{ text-align: center; margin: 0; font-size: 10.5pt; }}
h2 {{ font-size: 12pt; margin: 12pt 0 4pt; break-after: avoid; }}
h3 {{ font-size: 10.5pt; margin: 8pt 0 3pt; break-after: avoid; }}
img, table {{ break-inside: avoid; }}
p, li {{ margin: 3pt 0; text-align: justify; }}
ul, ol {{ margin: 3pt 0; padding-left: 18pt; }}
table {{ border-collapse: collapse; margin: 6pt auto; font-size: 9.5pt; }}
th, td {{ border-top: 0.5pt solid #999; border-bottom: 0.5pt solid #999; padding: 2pt 7pt; }}
th {{ border-top: 1pt solid #111; }}
img {{ display: block; width: 92%; margin: 6pt auto; }}
img.half {{ width: 52%; }}
code {{ font-size: 9pt; }}
a {{ color: #1a4f8b; text-decoration: none; }}
</style></head><body>
<h1>{info['title']}</h1><p class="sub">{info['subtitle']}</p><p class="sub">{info['author']}</p>
{html}</body></html>"""
(HERE / "report.html").write_text(page)
subprocess.run(["chromium", "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={HERE / 'report.pdf'}", (HERE / "report.html").as_uri()], check=True, capture_output=True)
print("wrote", HERE / "report.pdf")
