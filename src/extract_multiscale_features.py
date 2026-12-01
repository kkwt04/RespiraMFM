"""Offline, resumable multi-scale OPERA-CT feature extraction from an HDF5 split."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from RespFeatureExtractor.multiscale import MultiScaleOperaExtractor

def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)

def _resolve_audio_path(filename, source_audio_prefix=None, audio_root=None):
    if source_audio_prefix is None and audio_root is None:
        return filename
    if not source_audio_prefix or not audio_root:
        raise ValueError("--source-audio-prefix and --audio-root must be supplied together")
    try:
        relative_path = Path(filename).relative_to(source_audio_prefix)
    except ValueError as error:
        raise ValueError(
            f"{filename} is not below the declared source prefix {source_audio_prefix}"
        ) from error
    return str(Path(audio_root) / relative_path)


def extract(input_path, output_path, checkpoint_id, windows_ms, hops_ms, device,
            sample_rate=16000, n_mels=64, f_min=50, f_max=8000, input_sec=8,
            fft_sizes=(1024, 2048, 8192), source_audio_prefix=None, audio_root=None):
    with h5py.File(input_path, "r") as source:
        filenames = [_text(value) for value in source["filenames"][:]]
        labels = source["labels"][:]
        metadata = source["metadata"][:]
        preserved_ids = {
            name: source[name][:]
            for name in ("sample_id", "sample_ids", "subject_id", "subject_ids")
            if name in source
        }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extractor = MultiScaleOperaExtractor(
        windows_ms=windows_ms, hops_ms=hops_ms, sample_rate=sample_rate,
        n_mels=n_mels, f_min=f_min, f_max=f_max, fft_sizes=fft_sizes,
    )
    extractor.encoder.to(device)
    string_type = h5py.string_dtype(encoding="utf-8")
    mode = "a" if output_path.exists() else "w"
    with h5py.File(output_path, mode) as output:
        if "filenames" not in output:
            output.create_dataset("filenames", data=filenames, dtype=string_type)
            output.create_dataset("labels", data=labels)
            output.create_dataset("metadata", data=metadata, dtype=string_type)
            output.create_dataset("text_embeddings", data=np.empty((len(filenames), 0), dtype=np.float32))
            for scale in windows_ms:
                output.create_dataset(f"audio_embeddings_{scale}ms", shape=(len(filenames), 768), dtype="float32")
            output.create_dataset("completed", data=np.zeros(len(filenames), dtype=bool))
            for name, values in preserved_ids.items():
                output.create_dataset(name, data=values)
            output.attrs["windows_ms"] = json.dumps(list(windows_ms))
            output.attrs["hops_ms"] = json.dumps(list(hops_ms))
            output.attrs["fft_sizes"] = json.dumps(list(fft_sizes))
            output.attrs["sample_rate"] = sample_rate
            output.attrs["n_mels"] = n_mels
            output.attrs["f_min"] = f_min
            output.attrs["f_max"] = f_max
            output.attrs["input_sec"] = input_sec
            output.attrs["encoder_checkpoint"] = checkpoint_id
            if source_audio_prefix:
                output.attrs["source_audio_prefix"] = source_audio_prefix
                output.attrs["audio_root"] = audio_root
        elif "completed" not in output:
            # Recover an output file interrupted during initial HDF5 construction.
            if len(output["filenames"]) != len(filenames):
                raise ValueError("Incomplete cache does not match the requested input split")
            output.create_dataset("completed", data=np.zeros(len(filenames), dtype=bool))
            output.attrs["windows_ms"] = json.dumps(list(windows_ms))
            output.attrs["hops_ms"] = json.dumps(list(hops_ms))
            output.attrs["fft_sizes"] = json.dumps(list(fft_sizes))
            output.attrs["sample_rate"] = sample_rate
            output.attrs["n_mels"] = n_mels
            output.attrs["f_min"] = f_min
            output.attrs["f_max"] = f_max
            output.attrs["input_sec"] = input_sec
            output.attrs["encoder_checkpoint"] = checkpoint_id
        elif (
            json.loads(output.attrs["windows_ms"]) != list(windows_ms)
            or json.loads(output.attrs["hops_ms"]) != list(hops_ms)
            or json.loads(output.attrs.get("fft_sizes", "[]")) != list(fft_sizes)
            or output.attrs["sample_rate"] != sample_rate
        ):
            raise ValueError("Existing cache configuration does not match this extraction request")
        pending_indices = np.flatnonzero(~output["completed"][:])
        for index in pending_indices:
            filename = filenames[index]
            audio_path = _resolve_audio_path(filename, source_audio_prefix, audio_root)
            embeddings = extractor.extract(audio_path, device=device, input_sec=input_sec)
            for scale, embedding in zip(windows_ms, embeddings):
                if embedding.shape != (768,) or not np.isfinite(embedding).all():
                    raise ValueError(f"Invalid {scale}ms feature for {filename}")
                output[f"audio_embeddings_{scale}ms"][index] = embedding
            output["completed"][index] = True
            output.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-h5", required=True)
    parser.add_argument("--output-h5", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--windows-ms", nargs=3, type=int, default=[20, 100, 400])
    parser.add_argument("--hops-ms", nargs=3, type=int, default=[10, 50, 200])
    parser.add_argument("--fft-sizes", nargs=3, type=int, default=[1024, 2048, 8192])
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--f-min", type=float, default=50)
    parser.add_argument("--f-max", type=float, default=8000)
    parser.add_argument("--input-sec", type=float, default=8)
    parser.add_argument("--source-audio-prefix")
    parser.add_argument("--audio-root")
    parser.add_argument(
        "--device", default=None,
        help="Torch device; defaults to CUDA when available, otherwise CPU",
    )
    args = parser.parse_args()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    extract(
        args.input_h5, args.output_h5, args.checkpoint_id, tuple(args.windows_ms),
        tuple(args.hops_ms), device, args.sample_rate, args.n_mels,
        args.f_min, args.f_max, args.input_sec, tuple(args.fft_sizes),
        args.source_audio_prefix, args.audio_root,
    )
