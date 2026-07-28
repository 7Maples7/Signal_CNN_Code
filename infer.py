# -*- coding: utf-8 -*-
"""Run inference with a trained radar classifier."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils.data import DataLoader

try:
    from .dataset import (
        META_DIM,
        RadarSample,
        RadarSampleDataset,
        collate_radar_batch,
        load_records,
        resolve_meta_feature_indices,
    )
    from .model import RadarThreeBranchNet
    from .train import move_batch, resolve_device
except ImportError:
    from dataset import (  # type: ignore
        META_DIM,
        RadarSample,
        RadarSampleDataset,
        collate_radar_batch,
        load_records,
        resolve_meta_feature_indices,
    )
    from model import RadarThreeBranchNet  # type: ignore
    from train import move_batch, resolve_device  # type: ignore


def load_checkpoint(path: str | Path, device: torch.device):
    ckpt_path = str(Path(path).expanduser().resolve())
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    id_to_label_raw = ckpt.get("id_to_label", {})
    id_to_label = {int(k): str(v) for k, v in id_to_label_raw.items()}
    num_classes = len(id_to_label)
    meta_feature_names = ckpt.get("meta_feature_names")
    if meta_feature_names:
        _, meta_feature_names = resolve_meta_feature_indices(meta_feature_names)
    meta_dim = int(ckpt.get("meta_dim", len(meta_feature_names) if meta_feature_names else META_DIM))
    model = RadarThreeBranchNet(num_classes=num_classes, meta_dim=meta_dim)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, id_to_label, meta_feature_names


def _record_metadata(rec: RadarSample) -> dict[str, Any]:
    return {
        "source_table": rec.source_table,
        "source_rowid": rec.source_rowid,
        "track_save_id": rec.source_track_save_id,
        "track_raw_id": rec.source_track_raw_id,
        "track_id": rec.source_track_id,
        "track_point_index": rec.source_track_point_index,
        "echo_index": rec.source_echo_index,
        "range_m": float(rec.range_m),
        "pw_us": float(rec.pw_us),
        "prt_us": float(rec.prt_us),
        "prt_nbr": float(rec.prt_nbr),
    }


@torch.no_grad()
def infer_records(
    records: Sequence[RadarSample],
    model: torch.nn.Module,
    id_to_label: Mapping[int, str],
    meta_feature_names: str | Sequence[str] | Sequence[int] | None,
    device: torch.device,
    batch_size: int = 32,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Run inference on already loaded radar samples."""
    source_records = list(records)
    if not source_records:
        return []

    dataset_records = [replace(rec, label=None) for rec in source_records]
    dataset = RadarSampleDataset(dataset_records, label_to_id={}, meta_features=meta_feature_names)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_radar_batch)

    outputs: list[dict[str, Any]] = []
    done = 0
    total = len(source_records)
    for batch in loader:
        sample_ids = batch["sample_id"]
        batch_records = source_records[done : done + len(sample_ids)]
        batch = move_batch(batch, device)
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        scores, preds = torch.max(probs, dim=1)
        for i, sample_id in enumerate(sample_ids):
            source_record = batch_records[i]
            prob_map = {
                id_to_label.get(j, str(j)): float(probs[i, j].detach().cpu().item())
                for j in range(len(id_to_label))
            }
            pred_id = int(preds[i].detach().cpu().item())
            outputs.append(
                {
                    "sample_id": sample_id,
                    "pred_id": pred_id,
                    "pred_label": id_to_label.get(pred_id, str(pred_id)),
                    "score": float(scores[i].detach().cpu().item()),
                    "probabilities": prob_map,
                    **_record_metadata(source_record),
                }
            )
        done += len(sample_ids)
        if progress_callback is not None:
            progress_callback(done, total)
    return outputs


def _track_group_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    rowid = item.get("source_rowid")
    track_save_id = item.get("track_save_id")
    track_raw_id = item.get("track_raw_id")
    if rowid is not None or track_save_id is not None or track_raw_id is not None:
        return (item.get("source_table", ""), rowid, track_save_id, track_raw_id)
    return (item.get("sample_id", ""),)


def aggregate_track_results(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Average echo probabilities for every recorded track row."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for item in results:
        groups.setdefault(_track_group_key(item), []).append(item)

    aggregated: list[dict[str, Any]] = []
    for key, items in groups.items():
        labels: list[str] = []
        for item in items:
            for label in dict(item.get("probabilities", {})):
                if label not in labels:
                    labels.append(label)
        avg_probs: dict[str, float] = {}
        for label in labels:
            avg_probs[label] = float(
                sum(float(dict(item.get("probabilities", {})).get(label, 0.0)) for item in items)
                / max(len(items), 1)
            )
        pred_label = max(avg_probs, key=avg_probs.get) if avg_probs else str(items[0].get("pred_label", ""))
        pred_id = next(
            (int(item["pred_id"]) for item in items if item.get("pred_label") == pred_label and "pred_id" in item),
            None,
        )
        ranges = [
            float(item.get("range_m", 0.0))
            for item in items
            if item.get("range_m") is not None
        ]
        track_points = {
            item.get("track_point_index")
            for item in items
            if item.get("track_point_index") is not None
        }
        first = items[0]
        aggregated.append(
            {
                "track_key": "|".join("" if part is None else str(part) for part in key),
                "source_table": first.get("source_table", ""),
                "source_rowid": first.get("source_rowid"),
                "track_save_id": first.get("track_save_id"),
                "track_raw_id": first.get("track_raw_id"),
                "track_id": first.get("track_id"),
                "echo_count": len(items),
                "track_point_count": len(track_points) if track_points else len(items),
                "pred_id": pred_id,
                "pred_label": pred_label,
                "score": float(avg_probs.get(pred_label, first.get("score", 0.0))),
                "range_min_m": min(ranges) if ranges else None,
                "range_max_m": max(ranges) if ranges else None,
                "range_mean_m": (sum(ranges) / len(ranges)) if ranges else None,
                "probabilities": avg_probs,
            }
        )

    return sorted(
        aggregated,
        key=lambda item: (
            item.get("source_rowid") is None,
            item.get("source_rowid") or 0,
            item.get("track_save_id") or 0,
            item.get("track_raw_id") or 0,
            str(item.get("track_key", "")),
        ),
    )


@torch.no_grad()
def infer(checkpoint: str, input_path: str, device_name: str = "auto", batch_size: int = 32) -> list[dict]:
    device = resolve_device(device_name)
    model, id_to_label, meta_feature_names = load_checkpoint(checkpoint, device)
    records = load_records(input_path, require_label=False)
    return infer_records(records, model, id_to_label, meta_feature_names, device, batch_size=batch_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer radar target class")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help=".npz/.db file or directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="", help="optional json output path")
    args = parser.parse_args()
    result = infer(args.checkpoint, args.input, args.device, args.batch_size)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).expanduser().resolve().write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
