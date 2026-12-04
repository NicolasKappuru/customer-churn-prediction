#!/bin/bash
# Renders every figures/*.drawio to a cropped PNG with headless Firefox and the
# official draw.io viewer (the diagram is drawn locally in the page).
#   bash docs/final/figures/render_png.sh        (run from the repository root)
# For vector output, open the .drawio file in draw.io and use File > Export as > PDF.
set -euo pipefail
FIG="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
mkdir -p "$TMP/profile"
python3 - "$FIG" "$TMP" <<'PY'
import html, json, pathlib, sys
fig, tmp = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
for f in sorted(fig.glob("*.drawio")):
    cfg = {"highlight": "#0000ff", "nav": False, "resize": True, "toolbar": "", "xml": f.read_text()}
    (tmp / f"{f.stem}.html").write_text(
        '<!DOCTYPE html><html><body style="margin:0;background:#fff">'
        f'<div class="mxgraph" style="width:1500px" data-mxgraph="{html.escape(json.dumps(cfg), quote=True)}"></div>'
        '<script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script></body></html>')
PY
for page in "$TMP"/*.html; do
  name="$(basename "$page" .html)"
  timeout 90 firefox --headless --no-remote --profile "$TMP/profile" --window-size=1500,820 \
    --screenshot "$TMP/$name.png" "file://$page" >/dev/null 2>&1
done
python3 - "$FIG" "$TMP" <<'PY'
import pathlib, sys
from PIL import Image, ImageOps
fig, tmp = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
for f in sorted(tmp.glob("*.png")):
    im = Image.open(f).convert("RGB")
    l, t, r, b = ImageOps.invert(im).getbbox()
    im.crop((max(l - 20, 0), max(t - 20, 0), min(r + 20, im.width), min(b + 20, im.height))).save(fig / f.name)
    print(fig / f.name)
PY
rm -rf "$TMP"
