import json
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image
from preprocessing.build_banglawild_manifest import build_banglawild_manifest
from preprocessing.build_coco_manifest import build_coco_manifest
from preprocessing.build_fleurs_manifest import build_fleurs_manifest
from preprocessing.build_open_images_manifest import build_open_images_manifest
from preprocessing.dataset_audit import audit_records
from preprocessing.hashing import dhash_image, hamming_distance, sha256_file
from preprocessing.manifest import assign_group_splits, read_jsonl, validate_manifest, write_jsonl


def _record(sample_id: str, *, group: str = "g1", task: str = "ocr", **extra):
    record = {
        "sample_id": sample_id,
        "dataset": "test_dataset",
        "task": task,
        "split": "train",
        "source_group": group,
        "path": f"files/{sample_id}.jpg",
        "license": "CC-BY-4.0",
    }
    record.update(extra)
    return record


def test_group_split_is_deterministic_and_keeps_groups_together() -> None:
    records = [
        _record(f"s{i}", group=f"group-{i // 2}") for i in range(200)
    ]
    first = assign_group_splits(records, seed=42)
    second = assign_group_splits(records, seed=42)

    assert [(r["sample_id"], r["split"]) for r in first] == [
        (r["sample_id"], r["split"]) for r in second
    ]
    # Original records are untouched.
    assert all(r["split"] == "train" for r in records)

    group_to_splits: dict[str, set[str]] = {}
    for record in first:
        group_to_splits.setdefault(record["source_group"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in group_to_splits.values())
    assert {next(iter(s)) for s in group_to_splits.values()} == {"train", "val", "test"}


def test_split_ratios_are_approximately_respected() -> None:
    records = [_record(f"s{i}", group=f"g-{i}") for i in range(1000)]
    split_records = assign_group_splits(records, seed=7, ratios=(0.8, 0.1, 0.1))
    counts = {"train": 0, "val": 0, "test": 0}
    for record in split_records:
        counts[record["split"]] += 1
    assert 0.75 <= counts["train"] / 1000 <= 0.85
    assert 0.06 <= counts["val"] / 1000 <= 0.14
    assert 0.06 <= counts["test"] / 1000 <= 0.14


def test_manifest_roundtrip_and_validation(tmp_path: Path) -> None:
    records = [_record("a", text="আমি"), _record("b", text="hello")]
    path = tmp_path / "manifest.jsonl"
    write_jsonl(path, records)
    loaded = read_jsonl(path)
    assert loaded == records
    validate_manifest(loaded)


def test_audit_finds_schema_bbox_and_leakage_errors() -> None:
    records = [
        _record(
            "a",
            task="detection",
            labels=[{"class": "Door", "bbox": [0.1, 0.1, 0.5, 0.5]}],
            sha256="samehash",
        ),
        _record(
            "b",
            split="val",
            task="detection",
            labels=[{"class": "Door", "bbox": [0.8, 0.8, 0.5, 0.5]}],
            sha256="samehash",
        ),
        _record("c", group="g2", task="ocr", text=""),
        _record("d", group="g1", task="ocr", text="ok", sha256="other"),
    ]
    report = audit_records(records, check_files=False)
    codes = {e["code"] for e in report["errors"]}
    assert "invalid_bbox" in codes
    assert "missing_text" in codes
    assert "cross_split_exact_duplicate" in codes
    assert "group_split_leakage" in codes
    assert report["class_counts"]["Door"]["train"] == 1
    assert report["class_counts"]["Door"]["val"] == 1


def test_audit_reports_class_imbalance_warning() -> None:
    labels_many = [{"class": "Door", "bbox": [0.0, 0.0, 0.5, 0.5]}] * 12
    labels_one = [{"class": "Stairs", "bbox": [0.0, 0.0, 0.5, 0.5]}]
    records = [
        _record("a", task="detection", group="g1", labels=labels_many),
        _record("b", task="detection", group="g2", labels=labels_one),
    ]
    report = audit_records(records, check_files=False)
    assert report["summary"]["detection_train_imbalance_ratio"] == 12.0
    assert any(w["code"] == "class_imbalance" for w in report["warnings"])


def test_audit_eval_only_manifest_has_no_missing_train_warning() -> None:
    records = [
        _record(
            "eval-1",
            split="val",
            task="detection",
            labels=[{"class": "Door", "bbox": [0.1, 0.2, 0.3, 0.4]}],
        )
    ]
    report = audit_records(records, check_files=False)
    assert report["errors"] == []
    assert not any(w["code"] == "class_missing_from_train" for w in report["warnings"])


def test_build_coco_manifest_normalises_bboxes(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    coco_dir = data_root / "objects" / "coco_2017"
    images_dir = coco_dir / "raw" / "val2017"
    ann_dir = coco_dir / "raw" / "annotations"
    images_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    (images_dir / "000000000001.jpg").write_bytes(b"fake-image")
    (images_dir / "000000000002.jpg").write_bytes(b"fake-background")
    coco = {
        "images": [
            {"id": 1, "file_name": "000000000001.jpg", "width": 100, "height": 50},
            {"id": 2, "file_name": "000000000002.jpg", "width": 100, "height": 50},
        ],
        "categories": [{"id": 7, "name": "Door"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 5, 20, 10], "iscrowd": 0}
        ],
    }
    (ann_dir / "instances_val2017.json").write_text(json.dumps(coco), encoding="utf-8")

    out_manifest = coco_dir / "manifests" / "manifest.jsonl"
    stats = build_coco_manifest(
        coco_dir=coco_dir, data_root=data_root, out_manifest=out_manifest
    )
    records = read_jsonl(out_manifest)
    assert stats["records"] == 1
    assert stats["skipped_images_without_labels"] == 1
    assert records[0]["sample_id"] == "coco_2017:val:1"
    assert records[0]["labels"] == [{"class": "Door", "bbox": [0.1, 0.1, 0.2, 0.2]}]
    assert records[0]["path"] == "objects/coco_2017/raw/val2017/000000000001.jpg"


def test_build_coco_manifest_clamps_rounded_bbox_edges(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    coco_dir = data_root / "objects" / "coco_2017"
    images_dir = coco_dir / "raw" / "val2017"
    ann_dir = coco_dir / "raw" / "annotations"
    images_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    (images_dir / "edge.jpg").write_bytes(b"fake-image")
    coco = {
        "images": [{"id": 9, "file_name": "edge.jpg", "width": 1_000_000, "height": 1_000_000}],
        "categories": [{"id": 1, "name": "motorcycle"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 9,
                "category_id": 1,
                "bbox": [50314, 317188, 1_000_000 - 50314, 1_000_000 - 317188],
                "iscrowd": 0,
            }
        ],
    }
    (ann_dir / "instances_val2017.json").write_text(json.dumps(coco), encoding="utf-8")
    out_manifest = coco_dir / "manifests" / "manifest.jsonl"
    build_coco_manifest(coco_dir=coco_dir, data_root=data_root, out_manifest=out_manifest)
    records = read_jsonl(out_manifest)
    x, y, w, h = records[0]["labels"][0]["bbox"]
    assert x + w <= 1.0
    assert y + h <= 1.0
    report = audit_records(records, base_dir=data_root, check_files=False)
    assert report["errors"] == []


def test_build_fleurs_manifest_reads_tsv_and_wav(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    fleurs_dir = data_root / "speech" / "fleurs_bn"
    audio_dir = fleurs_dir / "raw" / "test"
    audio_dir.mkdir(parents=True)
    wav_path = audio_dir / "utt1.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000, subtype="FLOAT")
    tsv = "123\tutt1.wav\traw text\tটেক্সট\tট ে ক ্ স ্ ট\t16000\tMALE"
    (fleurs_dir / "raw" / "test.tsv").write_text(tsv + "\n", encoding="utf-8")

    out_manifest = fleurs_dir / "manifests" / "manifest.jsonl"
    stats = build_fleurs_manifest(
        fleurs_dir=fleurs_dir, data_root=data_root, out_manifest=out_manifest
    )
    records = read_jsonl(out_manifest)
    assert stats["records"] == 1
    assert stats["declared_sample_mismatches"] == 0
    assert records[0]["task"] == "asr"
    assert records[0]["split"] == "test"
    assert records[0]["text"] == "টেক্সট"
    assert records[0]["duration_s"] == 1.0
    assert records[0]["path"] == "speech/fleurs_bn/raw/test/utt1.wav"
    assert len(records[0]["sha256"]) == 64


def test_build_fleurs_manifest_supports_dataset_name_and_language(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    fleurs_dir = data_root / "speech" / "fleurs_en"
    audio_dir = fleurs_dir / "raw" / "test"
    audio_dir.mkdir(parents=True)
    wav_path = audio_dir / "utt1.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000, subtype="FLOAT")
    tsv = "123\tutt1.wav\traw text\thello world\thello world\t16000\tFEMALE"
    (fleurs_dir / "raw" / "test.tsv").write_text(tsv + "\n", encoding="utf-8")

    out_manifest = fleurs_dir / "manifests" / "manifest.jsonl"
    stats = build_fleurs_manifest(
        fleurs_dir=fleurs_dir,
        data_root=data_root,
        out_manifest=out_manifest,
        language="en_us",
        dataset_name="fleurs_en",
    )
    records = read_jsonl(out_manifest)
    assert stats["records"] == 1
    assert stats["language"] == "en_us"
    assert records[0]["dataset"] == "fleurs_en"
    assert records[0]["sample_id"] == "fleurs_en:en_us:test:utt1"
    assert records[0]["path"] == "speech/fleurs_en/raw/test/utt1.wav"


def test_build_banglawild_manifest_handles_png_fallback_and_nfc(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    bw_dir = data_root / "bengali_ocr" / "banglawild"
    images_dir = bw_dir / "raw" / "images"
    images_dir.mkdir(parents=True)
    Image.new("RGB", (32, 24), "white").save(images_dir / "SHIP_00001.png")
    Image.new("RGB", (32, 24), "gray").save(images_dir / "DIP_00002.jpg")
    # Unicode NFC decomposes Bengali YYA (U+09DF) into YA + NUKTA (composition exclusion).
    nfc_input = "\u09df"
    csv_text = (
        "Serial,file_name,ground_truth,Context,Content,Curved Text,Occlusion,Font Style,Background Complexity\n"
        f"1.0,SHIP_00001.jpg,{nfc_input},Wall,Creative Writing,No,,Handwritten,Clean\n"
        f",DIP_00002.jpg,দরজা,Signboard,Advertisement,No,Partial,Printed,Clean\n"
    )
    (bw_dir / "raw" / "BanglaWild_master.csv").write_text(csv_text, encoding="utf-8")
    out_manifest = bw_dir / "manifests" / "manifest.jsonl"
    stats = build_banglawild_manifest(
        banglawild_dir=bw_dir, data_root=data_root, out_manifest=out_manifest
    )
    records = read_jsonl(out_manifest)
    assert stats["records"] == 2
    assert stats["extension_mismatches_resolved"] == 1
    assert {r["sample_id"] for r in records} == {
        "banglawild:SHIP_00001",
        "banglawild:DIP_00002",
    }
    by_id = {r["sample_id"]: r for r in records}
    assert by_id["banglawild:SHIP_00001"]["path"].endswith("SHIP_00001.png")
    assert by_id["banglawild:SHIP_00001"]["text"] == "\u09af\u09bc"
    assert by_id["banglawild:SHIP_00001"]["meta"]["actual_file_name"] == "SHIP_00001.png"
    assert all(r["split"] == "test" for r in records)


def test_build_open_images_manifest_converts_boxes(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    oi_dir = data_root / "obstacles" / "open_images_v7"
    matched_dir = oi_dir / "raw" / "matched"
    images_dir = oi_dir / "raw" / "images"
    matched_dir.mkdir(parents=True)
    images_dir.mkdir(parents=True)
    Image.new("RGB", (64, 48), "white").save(images_dir / "abc123.jpg")
    row = {
        "image_id": "abc123",
        "file_name": "abc123.jpg",
        "width": 64,
        "height": 48,
        "target_labels": ["Door"],
        "mirror_shard": "0000",
        "objects": [
            {"label": "Door", "xmin": 0.1, "xmax": 0.2, "ymin": 0.3, "ymax": 0.4},
            {"label": "Chair", "xmin": 0.5, "xmax": 0.9, "ymin": 0.5, "ymax": 1.0},
        ],
    }
    (matched_dir / "0000.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (oi_dir / "raw" / "validation-images-with-rotation.csv").write_text(
        "ImageID,License,OriginalLandingURL,Author\n"
        "abc123,https://creativecommons.org/licenses/by/2.0/,https://example.test/x,Someone\n",
        encoding="utf-8",
    )
    out_manifest = oi_dir / "manifests" / "manifest.jsonl"
    stats = build_open_images_manifest(
        oi_dir=oi_dir, data_root=data_root, out_manifest=out_manifest
    )
    records = read_jsonl(out_manifest)
    assert stats["records"] == 1
    assert records[0]["sample_id"] == "open_images_v7:val:abc123"
    assert records[0]["split"] == "val"
    assert "CC-BY-2.0" in records[0]["license"]
    labels = {label["class"]: label["bbox"] for label in records[0]["labels"]}
    assert labels["Door"] == [0.1, 0.3, 0.1, 0.1]
    assert labels["Chair"] == [0.5, 0.5, 0.4, 0.5]
    report = audit_records(records, base_dir=data_root, check_files=False)
    assert report["errors"] == []


def test_dhash_and_sha256(tmp_path: Path) -> None:
    base = Image.new("RGB", (64, 64), "white")
    for x in range(32):
        for y in range(64):
            base.putpixel((x, y), (0, 0, 0))
    img1 = tmp_path / "one.png"
    img2 = tmp_path / "two.png"
    img3 = tmp_path / "three.png"
    base.save(img1)
    base.resize((128, 128)).save(img2)  # resized duplicate
    other = Image.new("RGB", (64, 64), "white")
    other.save(img3)  # completely different image

    assert sha256_file(img1) == sha256_file(img1)
    assert len(sha256_file(img1)) == 64
    h1, h2, h3 = dhash_image(img1), dhash_image(img2), dhash_image(img3)
    assert hamming_distance(h1, h2) <= 2
    assert hamming_distance(h1, h3) > 2
