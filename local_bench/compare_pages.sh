#!/bin/zsh
# Side-by-side pages: compare_pages.sh "<original pdf>" "<our musicxml>" <out dir>
# Writes "page-N (original left, ours right).png" and "<name> (new).pdf" in <out dir>.
set -e
PDF="$1"; XML="$2"; D="$3"; HERE="${0:A:h}"; N="${${XML:t}%.musicxml}"
mkdir -p "$D"; cd "$D"
M="/Applications/MuseScore 4.app/Contents/MacOS/mscore"
"$M" -r 110 -o r.png "$XML" >/dev/null 2>&1 || true
"$M" -o "$N.pdf" "$XML" >/dev/null 2>&1 || true
pdftoppm -r 110 -png "$PDF" o
"$HERE/.venv-homr/bin/python" - <<'EOF'
import cv2, numpy as np, glob, os, re
for a_path in sorted(glob.glob('o-*.png')):
    n = int(re.findall(r'\d+', a_path)[-1])
    b_path = next((p for p in glob.glob('r-*.png') if int(re.findall(r'\d+', p)[-1]) == n), None)
    a = cv2.imread(a_path)
    b = cv2.imread(b_path) if b_path else np.full_like(a, 255)
    h = max(a.shape[0], b.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(f'page-{n} (original left, ours right).png', np.hstack([pad(a), pad(b)]))
for f in glob.glob('o-*.png') + glob.glob('r-*.png'):
    os.remove(f)
EOF
