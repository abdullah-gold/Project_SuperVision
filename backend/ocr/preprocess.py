"""Image loading/preprocessing and reading-order helpers for OCR engines."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


def load_image_rgb(image: Image.Image | str | Path | bytes) -> Image.Image:
    """Load a PIL image, path, or encoded bytes as RGB (does not mutate input)."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil:
            return pil.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        from io import BytesIO

        with Image.open(BytesIO(image)) as pil:
            return pil.convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def prepare_image(
    image: Image.Image | str | Path | bytes,
    *,
    max_side: int = 1280,
    autocontrast: bool = False,
    grayscale: bool = False,
) -> Image.Image:
    """Standardise input before OCR: RGB, optional downsample to max side, optional contrast.

    Downsampling large phone/scene photos keeps OCR memory bounded on the 4 GiB GPU
    (EasyOCR previously hit ~2.7 GB on an un-capped 3425x2170 BanglaWild image).
    Small synthetic line images are left at their original resolution.
    """
    img = load_image_rgb(image)
    if max_side and max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        new_size = (
            max(1, round(img.width * scale)),
            max(1, round(img.height * scale)),
        )
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    if autocontrast:
        img = ImageOps.autocontrast(img.convert("L") if grayscale else img)
    elif grayscale:
        img = img.convert("L")
    return img


def sort_reading_order(lines: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort OCR line dicts top-to-bottom, left-to-right by vertical-overlap rows.

    Boxes on the same visual row are grouped when their vertical centres differ by
    at most half the taller box height, then ordered by left edge. This avoids
    splitting mixed-height lines (e.g. Bengali + Latin) into separate rows, which
    a fixed row grid did on synthetic Banglish images. Stable for ties; entries
    without a box keep their relative order after boxed entries.
    """
    boxed: list[tuple[int, dict[str, Any], float, float, float, float]] = []
    unboxed: list[dict[str, Any]] = []
    for idx, item in enumerate(lines):
        box = item.get("box")
        if box is None:
            unboxed.append(item)
            continue
        x0, y0, x1, y1 = (float(v) for v in box[:4])
        boxed.append((idx, item, x0, y0, x1, max(1.0, y1 - y0)))
    if not boxed:
        return list(unboxed)
    boxed.sort(key=lambda t: (t[3] + 0.5 * t[5], t[2], t[0]))
    rows: list[dict[str, Any]] = []
    for idx, item, x0, y0, _x1, height in boxed:
        cy = y0 + 0.5 * height
        if rows and abs(cy - rows[-1]["cy"]) <= 0.5 * max(height, rows[-1]["max_h"]):
            row = rows[-1]
            n = len(row["items"])
            row["cy"] = (row["cy"] * n + cy) / (n + 1)
            row["max_h"] = max(row["max_h"], height)
            row["items"].append((x0, idx, item))
        else:
            rows.append(
                {"cy": cy, "max_h": height, "items": [(x0, idx, item)]}
            )
    result: list[dict[str, Any]] = []
    for row in rows:
        result.extend(item for _x0, _idx, item in sorted(row["items"], key=lambda t: (t[0], t[1])))
    result.extend(unboxed)
    return result


def join_lines_text(lines: Sequence[dict[str, Any]] | Sequence[Any]) -> str:
    """Join line texts in given order with single spaces, skipping empty strings."""
    parts = []
    for line in lines:
        text = line.get("text", "") if isinstance(line, dict) else str(line)
        text = " ".join(str(text).split())
        if text:
            parts.append(text)
    return " ".join(parts)
