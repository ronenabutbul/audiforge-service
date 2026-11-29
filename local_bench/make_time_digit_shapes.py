"""Writes app/time_digit_shapes.py: the time-signature digits of three
open music fonts (Bravura, Leland, Petaluma; SIL Open Font License), each
as a 16 x 24 bitmap. `grand_staff._font_digit` compares a printed digit
with them. Run once, from local_bench, on a Mac that has the fonts:

    .venv-homr/bin/python make_time_digit_shapes.py
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ("Bravura", "Leland", "Petaluma")
TIME_SIG_0 = 0xE080  # SMuFL timeSig0


def bitmap(font: str, digit: int) -> str:
    face = ImageFont.truetype(f"/Library/Fonts/{font}.otf", 200)
    image = Image.new("L", (400, 600), 0)
    ImageDraw.Draw(image).text((100, 300), chr(TIME_SIG_0 + digit), font=face,
                               fill=255, anchor="ls")
    ink = np.asarray(image) > 128
    ys, xs = np.where(ink)
    glyph = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    small = cv2.resize(glyph.astype(np.float32), (16, 24),
                       interpolation=cv2.INTER_AREA) > 0.5
    return np.packbits(small).tobytes().hex()


lines = ['"""Time-signature digits of open music fonts as 16 x 24 bitmaps (hex,',
         'row by row). Written by local_bench/make_time_digit_shapes.py."""',
         "", "SHAPES = ("]
for font in FONTS:
    for digit in range(10):
        lines.append(f'    ({digit}, "{bitmap(font, digit)}"),  # {font}')
lines.append(")")
Path(__file__).resolve().parent.parent.joinpath(
    "app", "time_digit_shapes.py").write_text("\n".join(lines) + "\n")
