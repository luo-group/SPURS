"""Regenerate the README figure from the included architecture crops.

Run with Python and PyMuPDF installed: python assets/make_overview.py
The SVG embeds the crops and keeps new diagram elements editable.
"""

import base64
from pathlib import Path
from xml.etree import ElementTree

import fitz

root = Path(__file__).resolve().parent


def embedded(name):
    return "data:image/png;base64," + base64.b64encode((root / name).read_bytes()).decode()


svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1540" viewBox="0 0 1800 1540">
<defs>
  <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#617287"/></marker>
  <style>text {font-family:Arial,Helvetica,sans-serif;fill:#233348} .title {font-size:32px;font-weight:bold} .body {font-size:25px} .note {font-size:23px} .arrow {fill:none;stroke:#617287;stroke-width:3;marker-end:url(#arrow)}</style>
</defs>
<rect width="1800" height="1540" fill="white"/>
<text x="60" y="88" font-size="58" font-weight="bold">SPURS</text>
<text x="320" y="78" font-size="31">One model family · Stability and function</text>

<rect x="60" y="140" width="790" height="420" rx="24" fill="#fafbfc" stroke="#e3e8ee" stroke-width="2"/>
<rect x="60" y="140" width="790" height="8" rx="4" fill="#2d7dd2"/>
<text x="88" y="197" class="title" style="fill:#2d7dd2">SPURS1</text>
<text x="88" y="239" class="note">Rewiring pretrained structure and sequence models</text>
<image x="95" y="268" width="720" height="273" href="__SPURS1__"/>

<rect x="890" y="140" width="850" height="420" rx="24" fill="#fafbfc" stroke="#e3e8ee" stroke-width="2"/>
<rect x="890" y="140" width="850" height="8" rx="4" fill="#8068bb"/>
<text x="918" y="197" class="title" style="fill:#8068bb">SPURS2</text>
<text x="918" y="239" class="note">Shared stability expert + pairwise epistasis correction</text>
<image x="918" y="265" width="794" height="277" href="__SPURS2__"/>

<rect x="60" y="610" width="1680" height="890" rx="24" fill="#fffaf4" stroke="#e3e8ee" stroke-width="2"/>
<rect x="60" y="610" width="1680" height="8" rx="4" fill="#e98b2c"/>
<text x="88" y="667" class="title" style="fill:#e98b2c">SPURSx</text>
<text x="88" y="709" class="note">Function-preserving stabilization</text>
<image x="95" y="736" width="1610" height="740" href="__SPURSX__"/>
</svg>'''
svg = svg.replace("__SPURS1__", embedded("spurs1-architecture.png"))
svg = svg.replace("__SPURS2__", embedded("spurs2-architecture.png"))
svg = svg.replace("__SPURSX__", embedded("spursx-figure1b.png"))
# Inline styles keep the exported PNG consistent across SVG renderers.
tree = ElementTree.fromstring(svg)
for element in tree.iter():
    if element.tag.endswith("}text"):
        element.set("font-family", "Arial,Helvetica,sans-serif")
        element.set("fill", "#233348")
        category = element.get("class")
        if category in ("title", "body", "note"):
            element.set("font-size", {"title": "32", "body": "25", "note": "23"}[category])
        if category == "title":
            element.set("font-weight", "bold")
        if element.get("style", "").startswith("fill:"):
            element.set("fill", element.get("style").split(":", 1)[1])
    if element.get("class") == "arrow":
        element.set("fill", "none")
        element.set("stroke", "#617287")
        element.set("stroke-width", "3")
        element.set("marker-end", "url(#arrow)")
ElementTree.register_namespace("", "http://www.w3.org/2000/svg")
svg = ElementTree.tostring(tree, encoding="unicode")
(root / "overview.svg").write_text(svg)
document = fitz.open(stream=svg.encode(), filetype="svg")
pdf = fitz.open("pdf", document.convert_to_pdf())
pdf[0].get_pixmap().save(str(root / "overview.png"))
