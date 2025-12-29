#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate two hollow-circle control images for ControlNet.
----------------------------------------------------------
1️⃣ control1.png : one circle at top-left, one at bottom-right
2️⃣ control2.png : one circle at top, one at bottom
Both on black background, white circle outlines.
"""

from PIL import Image, ImageDraw
import os

def make_outline_circle(path, pos1, pos2, r=80, line_width=5, size=512):
    """Create a black image with two white-outlined circles."""
    img = Image.new("RGB", (size, size), "black")
    draw = ImageDraw.Draw(img)
    for pos in [pos1, pos2]:
        x, y = pos
        draw.ellipse(
            [x - r, y - r, x + r, y + r],
            outline="white", width=line_width
        )
    img.save(path)
    print(f"[Saved] {path}")

def main():
    os.makedirs("./control_images", exist_ok=True)

    # 1️⃣ 斜對角（左上＋右下）
    make_outline_circle(
        "./control_images/control1.png",
        pos1=(150, 150), pos2=(362, 362),
        r=80, line_width=5
    )

    # 2️⃣ 垂直排列（上＋下）
    make_outline_circle(
        "./control_images/control2.png",
        pos1=(256, 150), pos2=(256, 362),
        r=80, line_width=5
    )

if __name__ == "__main__":
    main()
