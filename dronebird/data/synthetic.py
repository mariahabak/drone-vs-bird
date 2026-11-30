"""A tiny synthetic YOLO data set (drawn birds and quadcopters on a sky).

Author: Mariah Habak. Only used for the smoke test, the pytest tests and a
fresh-clone check; the real experiments use the public "Bird vs Drone" data.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def _sky(size: int, rng: random.Random) -> Image.Image:
    top = (rng.randint(90, 160), rng.randint(140, 200), rng.randint(200, 255))
    bottom = (rng.randint(180, 235), rng.randint(200, 240), rng.randint(220, 255))
    image = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(image)
    for y in range(size):
        t = y / (size - 1)
        draw.line([(0, y), (size, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    for _ in range(rng.randint(0, 3)):  # soft clouds
        cx, cy, r = rng.randint(0, size), rng.randint(0, size), rng.randint(20, 70)
        draw.ellipse([cx - r, cy - r // 2, cx + r, cy + r // 2], fill=(245, 245, 250))
    return image.filter(ImageFilter.GaussianBlur(3))


def _draw_bird(draw: ImageDraw.ImageDraw, cx, cy, s, rng) -> None:
    colour = tuple(rng.randint(20, 80) for _ in range(3))
    lift = rng.uniform(-0.35, 0.25) * s
    width = max(1, int(s * 0.08))
    for side in (-1, 1):
        draw.line([(cx, cy), (cx + side * s * 0.25, cy - s * 0.15 + lift),
                   (cx + side * s * 0.5, cy + lift * 0.5)], fill=colour, width=width)
    draw.ellipse([cx - s * 0.08, cy - s * 0.06, cx + s * 0.08, cy + s * 0.08], fill=colour)


def _draw_drone(draw: ImageDraw.ImageDraw, cx, cy, s, rng) -> None:
    colour = tuple(rng.randint(30, 90) for _ in range(3))
    arm = s * 0.38
    width = max(1, int(s * 0.06))
    angle = rng.uniform(0, math.pi / 2)
    for k in range(4):
        a = angle + k * math.pi / 2
        x, y = cx + arm * math.cos(a), cy + arm * math.sin(a) * 0.45
        draw.line([(cx, cy), (x, y)], fill=colour, width=width)
        r = s * 0.13
        draw.ellipse([x - r, y - r * 0.35, x + r, y + r * 0.35], outline=colour, width=width)
    draw.rectangle([cx - s * 0.12, cy - s * 0.07, cx + s * 0.12, cy + s * 0.07], fill=colour)


def make_synthetic_yolo(root: str | Path, images: int = 160, size: int = 320, seed: int = 0,
                        videos: int = 16, copy_every: int = 8) -> Path:
    """Write ``root/{images,labels}`` and ``data.yaml``; returns ``root``.

    Every ``copy_every``-th frame also gets a slightly brighter re-encoded copy
    under an untraceable name ("DUP (k)"): only the near-duplicate search can
    find it, as with real frames whose video is unknown.
    """
    root = Path(root)
    rng = random.Random(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("nc: 2\nnames: ['bird', 'drone']\n")
    for index in range(images):
        video = index % videos
        label = video % 2  # every "video" shows one kind of object
        image = _sky(size, rng)
        draw = ImageDraw.Draw(image)
        lines = []
        for _ in range(rng.choice([1, 1, 2])):
            s = rng.uniform(14, 110)
            cx = rng.uniform(s / 2 + 2, size - s / 2 - 2)
            cy = rng.uniform(s / 2 + 2, size - s / 2 - 2)
            (_draw_bird if label == 0 else _draw_drone)(draw, cx, cy, s, rng)
            lines.append(f"{label} {cx/size:.5f} {cy/size:.5f} {s/size:.5f} {s*0.6/size:.5f}")
        stem = f"video{video:02d}_frame_{index:04d}"
        image.save(root / "images" / f"{stem}.jpg", quality=90)
        (root / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        if copy_every and index % copy_every == 0:
            copy = ImageEnhance.Brightness(image).enhance(1.04)
            copy.save(root / "images" / f"DUP ({index}).jpg", quality=75)
            (root / "labels" / f"DUP ({index}).txt").write_text("\n".join(lines) + "\n")
    return root
