"""Render docs/report.md to docs/report.pdf (pure-Python, Windows-friendly).

Uses the `markdown` library + `xhtml2pdf` so no GTK / pandoc dependency.

Usage:  python docs/build_pdf.py
"""

from __future__ import annotations

import re
from pathlib import Path

import markdown
from xhtml2pdf import pisa


REPO = Path(__file__).resolve().parents[1]
MD = REPO / "docs" / "report.md"
PDF = REPO / "docs" / "report.pdf"


CSS_STYLE = """
@page { size: Letter; margin: 0.8in 0.8in 0.9in 0.8in; }
body  { font-family: "Helvetica", Arial, sans-serif;
        font-size: 10.5pt; line-height: 1.4; color: #222; }
h1    { font-size: 20pt; color: #1B5E20; margin-top: 0.4em;
        border-bottom: 2pt solid #2E7D32; padding-bottom: 4pt; }
h2    { font-size: 14pt; color: #1B5E20; margin-top: 18pt;
        border-bottom: 1pt solid #ccc; padding-bottom: 2pt; }
h3    { font-size: 12pt; color: #2E7D32; margin-top: 14pt; }
code  { background: #f2f2f2; font-family: "Courier New", monospace;
        font-size: 9.5pt; padding: 0 2pt; }
pre   { background: #f2f2f2; padding: 8pt; font-family: "Courier New", monospace;
        font-size: 9pt; }
table { border-collapse: collapse; margin: 6pt 0; }
th    { background: #E8F5E9; border: 1pt solid #999; padding: 4pt 6pt;
        text-align: left; }
td    { border: 1pt solid #ccc; padding: 4pt 6pt; }
blockquote { border-left: 3pt solid #A5D6A7; padding-left: 10pt;
             color: #555; }
"""


def main() -> None:
    text = MD.read_text(encoding="utf-8")

    # Flatten LaTeX-ish math into monospace blocks - xhtml2pdf can't render MathML.
    text = re.sub(r"\$\$(.+?)\$\$", r"<pre><code>\1</code></pre>",
                  text, flags=re.DOTALL)
    text = re.sub(r"\$([^$\n]+)\$", r"<code>\1</code>", text)

    html_body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code"],
    )
    html = (
        "<html><head><meta charset='utf-8'>"
        f"<style>{CSS_STYLE}</style></head>"
        f"<body>{html_body}</body></html>"
    )

    with PDF.open("wb") as f:
        status = pisa.CreatePDF(src=html, dest=f, encoding="utf-8")
    if status.err:
        raise SystemExit(f"PDF build failed with {status.err} error(s)")
    print(f"Wrote {PDF.relative_to(REPO)} ({PDF.stat().st_size} bytes).")


if __name__ == "__main__":
    main()
