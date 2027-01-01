"""Keep the offline explorer's embedded renderer identical to the live lab."""
from pathlib import Path

docs = Path(__file__).resolve().parents[1] / "docs"
html = docs / "index.html"
code = (docs / "generate" / "scene.js").read_text("utf-8")
start = "// Begin shared binary scene"
stop = "// End shared binary scene"
source = html.read_text("utf-8")
prefix, rest = source.split(start, 1)
_, suffix = rest.split(stop, 1)
renderer = code.replace("export function binaryScene", "function binaryScene", 1)
html.write_text(prefix + start + "\n" + renderer + stop + suffix, encoding="utf-8", newline="\n")
