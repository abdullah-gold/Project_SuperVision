#!/usr/bin/env python3
"""Generate small synthetic English and Bengali-English mixed OCR datasets.

IMPORTANT: these images are rendered locally from seed phrase lists and system fonts
(Noto Bengali OFL-1.1, DejaVu fonts, Liberation fonts OFL-1.1). They are synthetic
pipeline-validation/test data only — NOT a real-world OCR benchmark. Report real-scene
results separately.

Outputs (under --data-root):
    english_ocr/synthetic_english_printed/      59 phrases x 4 variants
    bengali_ocr/synthetic_banglish_mixed/       40 phrases x 4 variants

Usage:
    uv run python ai-research/preprocessing/make_synthetic_en_mixed_ocr.py --variants 4 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

AI_RESEARCH = Path(__file__).resolve().parents[1]
if str(AI_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_RESEARCH))

from preprocessing.hashing import sha256_file
from preprocessing.manifest import assign_group_splits, write_jsonl

DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
DATA_DIR = Path(__file__).resolve().parent / "data"
EN_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
]
BN_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerifBengali-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerifBengali-Bold.ttf",
]
LATIN_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
SCRIPT_RUN = re.compile(r"[\u0980-\u09FF]+|[^\u0980-\u09FF]+")


def load_phrases(path: Path) -> list[str]:
    phrases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            phrases.append(unicodedata.normalize("NFC", line))
    if not phrases:
        raise ValueError(f"No phrases found in {path}")
    return phrases


def _load_fonts(paths: list[str]) -> list[str]:
    fonts = [p for p in paths if Path(p).is_file()]
    if not fonts:
        raise FileNotFoundError(f"No fonts found among: {paths}")
    return fonts


def _background_and_finish(
    image: Image.Image,
    *,
    bg_value: int,
    rotate_deg: float,
    blur_radius: float,
) -> Image.Image:
    if rotate_deg:
        image = image.rotate(
            rotate_deg,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=(bg_value, bg_value, bg_value),
        )
    if blur_radius > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return image


def render_single_script(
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
    scratch = Image.new("RGB", (16, 16), (bg_value, bg_value, bg_value))
    bbox = ImageDraw.Draw(scratch).textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pad_x = rng.randint(28, 60)
    pad_y = rng.randint(22, 42)
    width = max(140, text_w + 2 * pad_x)
    height = max(64, text_h + 2 * pad_y)
    image = Image.new("RGB", (width, height), (bg_value, bg_value, bg_value))
    draw = ImageDraw.Draw(image)
    draw.text(
        (pad_x - bbox[0], pad_y - bbox[1]),
        text,
        font=font,
        fill=(fg_value, fg_value, fg_value),
    )
    return _background_and_finish(
        image, bg_value=bg_value, rotate_deg=rotate_deg, blur_radius=blur_radius
    )


def render_mixed_script(
    text: str,
    *,
    bn_font_path: str,
    latin_font_path: str,
    font_size: int,
    rng: random.Random,
    rotate_deg: float,
    blur_radius: float,
) -> Image.Image:
    """Render mixed Bengali + Latin runs with per-script fonts on a shared baseline."""
    bg_value = rng.randint(225, 255)
    fg_value = rng.randint(0, 70)
    bn_font = ImageFont.truetype(
        bn_font_path, font_size, layout_engine=ImageFont.Layout.RAQM
    )
    latin_font = ImageFont.truetype(
        latin_font_path, max(12, font_size - 2), layout_engine=ImageFont.Layout.RAQM
    )
    runs: list[tuple[str, ImageFont.FreeTypeFont]] = []
    for part in SCRIPT_RUN.findall(text):
        is_bengali = any("\u0980" <= ch <= "\u09ff" for ch in part)
        runs.append((part, bn_font if is_bengali else latin_font))
    if not runs:
        raise ValueError("empty text")

    scratch = Image.new("RGB", (16, 16), (bg_value, bg_value, bg_value))
    scratch_draw = ImageDraw.Draw(scratch)
    widths = [scratch_draw.textlength(part, font=font) for part, font in runs]
    ascent = max(font.getmetrics()[0] for _, font in runs)
    descent = max(font.getmetrics()[1] for _, font in runs)
    pad_x = rng.randint(28, 60)
    pad_y = rng.randint(22, 42)
    width = max(140, round(sum(widths)) + 2 * pad_x)
    height = max(64, ascent + descent + 2 * pad_y)
    image = Image.new("RGB", (width, height), (bg_value, bg_value, bg_value))
    draw = ImageDraw.Draw(image)
    baseline = pad_y + ascent
    x = float(pad_x)
    for (part, font), part_w in zip(runs, widths, strict=True):
        draw.text(
            (x, baseline),
            part,
            font=font,
            fill=(fg_value, fg_value, fg_value),
            anchor="ls",
        )
        x += part_w
    return _background_and_finish(
        image, bg_value=bg_value, rotate_deg=rotate_deg, blur_radius=blur_radius
    )


def generate_dataset(
    *,
    dataset_name: str,
    category_dir: str,
    phrases_path: Path,
    data_root: Path,
    variants: int,
    seed: int,
    mixed: bool,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> list[dict]:
    rng = random.Random(seed if not mixed else seed + 1)
    phrases = load_phrases(phrases_path)
    en_fonts = _load_fonts(EN_FONTS if not mixed else LATIN_FONTS)
    bn_fonts = _load_fonts(BN_FONTS)
    out_dir = data_root / category_dir / dataset_name
    images_dir = out_dir / "processed" / "images"
    manifests_dir = out_dir / "manifests"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for phrase_idx, phrase in enumerate(phrases):
        group = f"phrase-{phrase_idx:03d}"
        for variant in range(variants):
            font_size = rng.randint(32, 50) if not mixed else rng.randint(32, 46)
            rotate_deg = rng.choice([0.0, 0.0, 0.0, -1.5, 1.5, -2.5, 2.5])
            blur_radius = rng.choice([0.0, 0.0, 0.0, 0.6, 1.0])
            if mixed:
                bn_font = rng.choice(bn_fonts)
                latin_font = rng.choice(en_fonts)
                image = render_mixed_script(
                    phrase,
                    bn_font_path=bn_font,
                    latin_font_path=latin_font,
                    font_size=font_size,
                    rng=rng,
                    rotate_deg=rotate_deg,
                    blur_radius=blur_radius,
                )
                font_meta = {
                    "bengali_font": Path(bn_font).name,
                    "latin_font": Path(latin_font).name,
                }
            else:
                font = rng.choice(en_fonts)
                image = render_single_script(
                    phrase,
                    font_path=font,
                    font_size=font_size,
                    rng=rng,
                    rotate_deg=rotate_deg,
                    blur_radius=blur_radius,
                )
                font_meta = {"font": Path(font).name}
            rel_path = Path(category_dir) / dataset_name / "processed" / "images" / (
                f"{phrase_idx:03d}_{variant}.png"
            )
            image.save(data_root / rel_path, format="PNG")
            records.append(
                {
                    "sample_id": f"{dataset_name}:{phrase_idx:03d}:{variant}",
                    "dataset": dataset_name,
                    "task": "ocr",
                    "split": "train",  # replaced by grouped split below
                    "source_group": group,
                    "path": rel_path.as_posix(),
                    "license": "synthetic (generated locally; fonts OFL-1.1 / DejaVu license)",
                    "text": phrase,
                    "sha256": sha256_file(data_root / rel_path),
                    "meta": {
                        "synthetic": True,
                        **font_meta,
                        "font_size": font_size,
                        "rotation_deg": rotate_deg,
                        "blur_radius": blur_radius,
                        "variant": variant,
                    },
                }
            )
    records = assign_group_splits(records, seed=seed, ratios=ratios)
    write_jsonl(manifests_dir / "manifest.jsonl", records)
    all_fonts = sorted({p for p in (bn_fonts + en_fonts) if Path(p).is_file()})
    meta = {
        "dataset": dataset_name,
        "synthetic": True,
        "mixed_script": mixed,
        "seed": seed,
        "variants_per_phrase": variants,
        "phrases": len(phrases),
        "samples": len(records),
        "phrases_file": phrases_path.name,
        "phrases_sha256": sha256_file(phrases_path),
        "fonts": [Path(p).name for p in all_fonts],
        "font_sha256": {Path(p).name: sha256_file(p) for p in all_fonts},
        "description": (
            "Synthetic OCR images rendered locally with Pillow + Raqm/HarfBuzz. "
            "Not real-world data; for pipeline validation and synthetic test splits only."
        ),
    }
    (manifests_dir / "generation_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--only",
        choices=("all", "english", "mixed"),
        default="all",
    )
    args = parser.parse_args(argv)

    specs = []
    if args.only in ("all", "english"):
        specs.append(
            {
                "dataset_name": "synthetic_english_printed",
                "category_dir": "english_ocr",
                "phrases_path": DATA_DIR / "en_seed_phrases.txt",
                "mixed": False,
            }
        )
    if args.only in ("all", "mixed"):
        specs.append(
            {
                "dataset_name": "synthetic_banglish_mixed",
                "category_dir": "bengali_ocr",
                "phrases_path": DATA_DIR / "mix_seed_phrases.txt",
                "mixed": True,
            }
        )
    for spec in specs:
        records = generate_dataset(
            data_root=args.data_root,
            variants=args.variants,
            seed=args.seed,
            **spec,
        )
        counts = {"train": 0, "val": 0, "test": 0}
        for record in records:
            counts[record["split"]] += 1
        print(
            f"Generated {len(records)} samples for {spec['dataset_name']} in "
            f"{args.data_root / spec['category_dir'] / spec['dataset_name']}; splits={counts}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
