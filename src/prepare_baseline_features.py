"""Prepare local CoughVID or ICBHI audio for the unmodified RespiraMFM baseline.

The resulting train_features.h5 and test_features.h5 files use the schema
consumed by AudioTextDataset.  This is intentionally a data-preparation tool:
it does not change the model or its training objective.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CoughVID includes WebM/Ogg recordings.  librosa correctly falls back to
# audioread for them; hide the repeated, non-actionable fallback warnings.
warnings.filterwarnings("ignore", message="PySoundFile failed. Trying audioread instead.")
warnings.filterwarnings("ignore", message="librosa.core.audio.__audioread_load")


def _write_manifest(rows, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("filepath", "label", "metadata", "split"))
        writer.writeheader()
        writer.writerows(rows)


def _stratified_split(rows, test_fraction: float, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    by_label: dict[int, list[dict]] = {0: [], 1: []}
    for row in rows:
        by_label[row["label"]].append(row)
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
        test_count = max(1, round(len(label_rows) * test_fraction))
        for row in label_rows[:test_count]:
            row["split"] = "test"
        for row in label_rows[test_count:]:
            row["split"] = "train"
    return rows


def coughvid_rows(audio_root: Path, test_fraction: float, seed: int, negatives_per_positive: int | None) -> list[dict]:
    metadata_path = audio_root / "metadata_compiled.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"CoughVID metadata not found: {metadata_path}")

    rows: list[dict] = []
    with metadata_path.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            status = (record.get("status") or "").strip()
            if status not in {"COVID-19", "healthy"}:
                continue
            uuid = record["uuid"].strip()
            audio_path = next((audio_root / f"{uuid}{suffix}" for suffix in (".wav", ".webm", ".ogg")
                               if (audio_root / f"{uuid}{suffix}").is_file()), None)
            if audio_path is None:
                continue
            context = "; ".join(
                f"{field}: {record[field].strip()}"
                for field in ("age", "gender", "respiratory_condition", "fever_muscle_pain")
                if (record.get(field) or "").strip()
            ) or "No participant metadata was provided."
            rows.append({
                "filepath": str(audio_path.resolve()),
                "label": int(status == "COVID-19"),
                "metadata": context,
                "split": "",
            })

    positives = [row for row in rows if row["label"] == 1]
    negatives = [row for row in rows if row["label"] == 0]
    if not positives:
        raise ValueError("No COVID-19-labelled CoughVID recordings were found")
    if negatives_per_positive is not None:
        rng = np.random.default_rng(seed)
        keep = min(len(negatives), len(positives) * negatives_per_positive)
        negatives = [negatives[index] for index in rng.permutation(len(negatives))[:keep]]
    return _stratified_split(positives + negatives, test_fraction, seed)


def icbhi_rows(audio_root: Path) -> list[dict]:
    diagnoses_path = audio_root / "ICBHI_Challenge_diagnosis.txt"
    splits_path = audio_root / "ICBHI_challenge_train_test.txt"
    if not diagnoses_path.is_file() or not splits_path.is_file():
        raise FileNotFoundError("ICBHI diagnosis and official train/test files are required")

    diagnoses = {}
    with diagnoses_path.open(encoding="utf-8") as handle:
        for line in handle:
            patient, diagnosis = line.rstrip("\n").split("\t")
            diagnoses[patient] = diagnosis
    splits = {}
    with splits_path.open(encoding="utf-8") as handle:
        for line in handle:
            recording, split = line.rstrip("\n").split("\t")
            splits[recording] = split

    audio_by_recording = {path.stem: path for path in audio_root.glob("*.wav")}
    # The release fixes the recording-equipment suffix of some files while the
    # official split file can retain the old suffix.  The first four filename
    # fields uniquely identify those recordings.
    audio_by_prefix = {"_".join(path.stem.split("_")[:4]): path for path in audio_root.glob("*.wav")}

    rows: list[dict] = []
    for recording, split in sorted(splits.items()):
        audio_path = audio_by_recording.get(recording)
        if audio_path is None:
            audio_path = audio_by_prefix.get("_".join(recording.split("_")[:4]))
        patient = recording.split("_", 1)[0]
        if audio_path is None or patient not in diagnoses:
            continue
        diagnosis = diagnoses[patient]
        rows.append({
            "filepath": str(audio_path.resolve()),
            "label": int(diagnosis == "COPD"),
            # Do not expose diagnosis in text context: it is the target label.
            "metadata": "No participant metadata was provided.",
            "split": split,
        })
    if not rows:
        raise ValueError("No ICBHI recordings joined to both diagnosis and official split metadata")
    return rows


def write_features(rows: list[dict], output_dir: Path) -> None:
    from RespFeatureExtractor.feature_extractor import OperaExtractor

    output_dir.mkdir(parents=True, exist_ok=True)
    extractor = OperaExtractor(pretrain="operaCT")
    extractor.model.eval()
    for split in ("train", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        if not split_rows:
            raise ValueError(f"No rows in {split!r} split")
        embeddings: list[np.ndarray] = []
        retained_rows: list[dict] = []
        for index, row in enumerate(split_rows, start=1):
            try:
                with torch.no_grad():
                    embedding = np.asarray(extractor.extract_opera_features(row["filepath"], input_sec=8)).reshape(-1)
                if embedding.shape != (768,):
                    raise ValueError(f"expected (768,), got {embedding.shape}")
                embeddings.append(embedding.astype(np.float32))
                retained_rows.append(row)
            except Exception as error:
                print(f"Skipping {row['filepath']}: {error}")
            if index % 10 == 0 or index == len(split_rows):
                print(f"{split}: {index}/{len(split_rows)}")

        if not retained_rows:
            raise RuntimeError(f"All {split} audio files failed feature extraction")
        path = output_dir / f"{split}_features.h5"
        string_type = h5py.string_dtype(encoding="utf-8")
        with h5py.File(path, "w") as store:
            store.create_dataset("filenames", data=[row["filepath"] for row in retained_rows], dtype=string_type)
            store.create_dataset("labels", data=np.asarray([row["label"] for row in retained_rows], dtype=np.int64))
            store.create_dataset("audio_embeddings", data=np.stack(embeddings))
            store.create_dataset("metadata", data=[row["metadata"] for row in retained_rows], dtype=string_type)
            store.create_dataset("text_embeddings", data=np.empty((len(retained_rows), 0), dtype=np.float32))
        _write_manifest(retained_rows, output_dir / f"{split}_manifest.csv")
        print(f"Wrote {path} ({len(retained_rows)} samples; labels={dict(Counter(row['label'] for row in retained_rows))})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("coughvid", "icbhi"), required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--negatives-per-positive", type=int, default=1,
                        help="CoughVID only; use 0 to retain every healthy recording")
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between zero and one")
    if args.dataset == "coughvid":
        ratio = None if args.negatives_per_positive == 0 else args.negatives_per_positive
        rows = coughvid_rows(args.audio_root, args.test_fraction, args.seed, ratio)
    else:
        rows = icbhi_rows(args.audio_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(rows, args.output_dir / "all_manifest.csv")
    (args.output_dir / "preparation.json").write_text(json.dumps({
        "dataset": args.dataset,
        "seed": args.seed,
        "test_fraction": args.test_fraction if args.dataset == "coughvid" else None,
        "negative_to_positive_ratio": args.negatives_per_positive if args.dataset == "coughvid" else None,
        "samples": len(rows),
        "labels": dict(Counter(row["label"] for row in rows)),
    }, indent=2), encoding="utf-8")
    write_features(rows, args.output_dir)


if __name__ == "__main__":
    main()
