#!/usr/bin/env python3
"""Generate a small synthetic printed Bengali OCR dataset for starter training.

IMPORTANT: this is synthetic data generated from a hand-written seed phrase list and
system Noto Bengali fonts (OFL-1.1). It is NOT a real-world benchmark and must not be
used to claim real OCR accuracy; validate on real images separately.

The generator uses Pillow with Raqm/HarfBuzz shaping so Bengali conjuncts render
correctly. Output is deterministic for a given seed.

Usage:
    uv run python ai-research/preprocessing/make_synthetic_bn_ocr.py \
        --data-root /mnt/supervision-ai/datasets --variants 4 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from preprocessing.hashing import sha256_file
    from preprocessing.manifest import assign_group_splits, write_jsonl
except ImportError:  # running from inside ai-research/preprocessing
    from hashing import sha256_file  # type: ignore[no-redef]
    from manifest import assign_group_splits, write_jsonl  # type: ignore[no-redef]

DATASET_NAME = "synthetic_bangla_printed"
DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
DEFAULT_PHRASES = Path(__file__).resolve().parent / "data" / "bn_seed_phrases.txt"
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerifBengali-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerifBengali-Bold.ttf",
]


def load_phrases(path: Path) -> list[str]:
    phrases: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            phrases.append(unicodedata.normalize("NFC", line))
    if not phrases:
        raise ValueError(f"No phrases found in {path}")
    return phrases


def render_sample(
    text: str,
    *,
    font_path: str,
    font_size: int,
    rng: random.Random,
    rotate_deg: float,
    blur_radius: float,
) -> Image.Image:
    font = ImageFont.truetype(font_path, font_size, layout_engine=ImageFont.Layout.RAQM)
    bg_value = rng.randint(225, 255)
    fg_value = rng.randint(0, 70)
    background = Image.new("RGB", (16, 16), (bg_value, bg_value, bg_value))
    temp_draw = ImageDraw.Draw(background)
    bbox = temp_draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pad_x = rng.randint(28, 60)
    pad_y = rng.randint(22, 42)
    width = max(120, text_w + 2 * pad_x)
    height = max(64, text_h + 2 * pad_y)

    image = Image.new("RGB", (width, height), (bg_value, bg_value, bg_value))
    draw = ImageDraw.Draw(image)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font,
              fill=(fg_value, fg_value, fg_value))

    if rotate_deg:
        image = image.rotate(rotate_deg, resample=Image.Resampling.BICUBIC,
                             expand=True, fillcolor=(bg_value, bg_value, bg_value))
    if blur_radius > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return image


def generate(
    *,
    data_root: Path,
    out_dir: Path,
    phrases_path: Path,
    variants: int = 4,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> list[dict]:
    rng = random.Random(seed)
    phrases = load_phrases(phrases_path)
    fonts = [f for f in FONT_CANDIDATES if Path(f).is_file()]
    if not fonts:
        raise FileNotFoundError("No Noto Bengali fonts found in expected paths")

    images_dir = out_dir / "processed" / "images"
    manifests_dir = out_dir / "manifests"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for phrase_idx, phrase in enumerate(phrases):
        group = f"phrase-{phrase_idx:03d}"
        for variant in range(variants):
            sample_id = f"{DATASET_NAME}:{phrase_idx:03d}:{variant}"
            font_path = rng.choice(fonts)
            font_size = rng.randint(34, 52)
            rotate_deg = rng.choice([0.0, 0.0, 0.0, -1.5, 1.5, -2.5, 2.5])
            blur_radius = rng.choice([0.0, 0.0, 0.0, 0.6, 1.0])
            image = render_sample(
                phrase,
                font_path=font_path,
                font_size=font_size,
                rng=rng,
                rotate_deg=rotate_deg,
                blur_radius=blur_radius,
            )
            rel_path = Path("bengali_ocr") / DATASET_NAME / "processed" / "images" / (
                f"{phrase_idx:03d}_{variant}.png"
            )
            image.save(data_root / rel_path, format="PNG")
            records.append(
                {
                    "sample_id": sample_id,
                    "dataset": DATASET_NAME,
                    "task": "ocr",
                    "split": "train",  # replaced by grouped split below
                    "source_group": group,
                    "path": rel_path.as_posix(),
                    "license": "synthetic (generated locally; fonts OFL-1.1)",
                    "text": phrase,
                    "sha256": sha256_file(data_root / rel_path),
                    "meta": {
                        "synthetic": True,
                        "font": Path(font_path).name,
                        "font_size": font_size,
                        "rotation_deg": rotate_deg,
                        "blur_radius": blur_radius,
                        "variant": variant,
                    },
                }
            )

    records = assign_group_splits(records, seed=seed, ratios=ratios)
    write_jsonl(manifests_dir / "manifest.jsonl", records)

    meta = {
        "dataset": DATASET_NAME,
        "synthetic": True,
        "seed": seed,
        "variants_per_phrase": variants,
        "phrases": len(phrases),
        "samples": len(records),
        "phrases_file": phrases_path.name,
        "phrases_sha256": sha256_file(phrases_path),
        "fonts": [Path(f).name for f in fonts],
        "font_sha256": {Path(f).name: sha256_file(f) for f in fonts},
        "description": (
            "Synthetic Bengali printed text rendered with Pillow + Raqm/HarfBuzz and "
            "system Noto Bengali fonts. Not real-world data."
        ),
    }
    (manifests_dir / "generation_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--phrases", type=Path, default=DEFAULT_PHRASES)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out_dir = args.out_dir or (args.data_root / "bengali_ocr" / DATASET_NAME)
    records = generate(
        data_root=args.data_root,
        out_dir=out_dir,
        phrases_path=args.phrases,
        variants=args.variants,
        seed=args.seed,
    )
    counts = {"train": 0, "val": 0, "test": 0}
    for record in records:
        counts[record["split"]] += 1
    print(f"Generated {len(records)} synthetic Bengali OCR samples in {out_dir}")
    print("Splits:", counts)
    print("Manifest:", out_dir / "manifests" / "manifest.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
