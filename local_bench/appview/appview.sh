#!/bin/zsh
# appview.sh <musicxml> <out dir> [first bar] [last bar]
# Draws a converted file the way the app's own viewer does: the app's
# normaliser (verovio_render_layer.js, run under node) and then the same
# Verovio version. Writes app-NN.png pages, or bars.png for a bar range,
# and prints what Verovio complained about and any bar squeezed to a strip.
# A crash here (exit 139) is a file the app cannot open.
D="${0:A:h}"; mkdir -p "$2"
node "$D/norm.js" "$1" "$2/normalised.musicxml" >/dev/null 2>&1 || { echo "NORMALISER FAILED"; exit 1 }
if [ -n "$3" ]; then
  "$D/.venv/bin/python" "$D/bars.py" "$2/normalised.musicxml" "$2/bars.png" $3 $4 2>/dev/null
else
  "$D/.venv/bin/python" "$D/render.py" "$2/normalised.musicxml" "$2" 2>/dev/null
fi
"$D/.venv/bin/python" "$D/sweep.py" load "$2/normalised.musicxml" 2>"$2/verovio.log" || echo "RENDER FAILED (exit $?)"
sed -E "s/'[^']*'/#/g; s/[0-9]+/#/g" "$2/verovio.log" | grep -v "^$" | sort | uniq -c | sort -rn | head -8
