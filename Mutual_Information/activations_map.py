from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import torch

from spare.spare_for_generation import select_functional_activations
from spare.utils import PROJ_DIR

logging.basicConfig(
    format="%(asctime)s - %(levelname)s %(name)s %(lineno)s: %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
)
logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


def _parse_layer_ids(text: str) -> list[int]:
    layer_ids: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        layer_ids.append(int(part))
    if not layer_ids:
        raise ValueError("layer_ids is empty")
    return layer_ids


def save_json(path: Path, obj: object, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


@torch.inference_mode()
def build_lid_use_context_indices(
    *,
    model_name: str,
    layer_ids: list[int],
    select_topk_proportion: float,
    mutual_information_dir: Path,
) -> dict[str, list[int]]:
    lid_to_context: dict[str, list[int]] = {}
    for layer_idx in layer_ids:
        mi_path = mutual_information_dir / f"layer-{layer_idx} mi_expectation.pt"
        logger.info("Load MI/E from %s", mi_path)
        mi_expectation = torch.load(mi_path, map_location="cpu")

        use_context_indices, _use_parameter_indices = select_functional_activations(
            mi_expectation["mi_scores"], mi_expectation["expectation"], select_topk_proportion
        )
        lid_to_context[str(layer_idx)] = [int(idx) for idx in use_context_indices.tolist()]

    logger.info("Collected context indices for %d layers (model=%s).", len(lid_to_context), model_name)
    return lid_to_context


@torch.inference_mode()
def build_positive_max_all_by_layer(mutual_information_dir: Path) -> dict[str, list[list[int | float]]]:
    pattern = re.compile(r"layer-(\d+)_positive_max\.pt$")
    result: dict[str, list[list[int | float]]] = {}

    if not mutual_information_dir.exists():
        raise FileNotFoundError(f"mutual_information_dir not found: {mutual_information_dir}")

    for path in sorted(mutual_information_dir.iterdir()):
        if not path.is_file():
            continue

        m = pattern.match(path.name)
        if not m:
            continue

        layer_id = int(m.group(1))
        logger.info("Process positive_max layer %d: %s", layer_id, path.name)
        x = torch.load(path, map_location="cpu")

        if isinstance(x, dict):
            data = list(x.values())[0]
        else:
            data = x

        cleaned: list[list[int | float]] = []
        for item in data:
            if len(item) != 2:
                continue
            fid, val = item
            cleaned.append([int(fid), float(val)])

        result[str(layer_id)] = cleaned

    logger.info("Collected positive_max for %d layers.", len(result))
    return result


def build_mapped_layer_data(
    *,
    lid_use_context_indices: dict[str, list[int]],
    positive_max_all_by_layer: dict[str, list[list[int | float]]],
) -> dict[str, list[list[int | float]]]:
    merged_result: dict[str, list[list[int | float]]] = {}
    for layer_id, context_indices in lid_use_context_indices.items():
        layer_id = str(layer_id)
        positive_max_values = positive_max_all_by_layer.get(layer_id, [])
        feature_dict = {int(fid): float(val) for fid, val in positive_max_values}
        merged_result[layer_id] = [[int(fid), feature_dict.get(int(fid), 0.0)] for fid in context_indices]
    return merged_result


def run(
    *,
    model_path: str = "meta-llama/Llama-3.1-8B",
    layer_ids: list[int] | None = None,
    select_topk_proportion: float = 0.01,
    lid_use_context_indices_path: Path | None = None,
    positive_max_all_by_layer_path: Path | None = None,
    mapped_layer_data_path: Path | None = None,
) -> None:
    model_name = Path(model_path).name
    if layer_ids is None:
        layer_ids = [13, 14, 15]

    mutual_information_dir = PROJ_DIR / "cache_data" / model_name / "mutual_information"
    lid_use_context_indices_path = lid_use_context_indices_path or (PROJ_DIR / "lid_use_context_indices.json")
    positive_max_all_by_layer_path = positive_max_all_by_layer_path or (PROJ_DIR / "positive_max_all_by_layer.json")
    mapped_layer_data_path = mapped_layer_data_path or (PROJ_DIR / "mapped_layer_data.json")

    lid_to_context = build_lid_use_context_indices(
        model_name=model_name,
        layer_ids=layer_ids,
        select_topk_proportion=select_topk_proportion,
        mutual_information_dir=mutual_information_dir,
    )
    save_json(lid_use_context_indices_path, lid_to_context, indent=2)
    logger.info("Saved %s", lid_use_context_indices_path)

    positive_max_all_by_layer = build_positive_max_all_by_layer(mutual_information_dir)
    save_json(positive_max_all_by_layer_path, positive_max_all_by_layer, indent=2)
    logger.info("Saved %s", positive_max_all_by_layer_path)

    mapped = build_mapped_layer_data(
        lid_use_context_indices=lid_to_context,
        positive_max_all_by_layer=positive_max_all_by_layer,
    )
    save_json(mapped_layer_data_path, mapped, indent=2)
    logger.info("Saved %s", mapped_layer_data_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build activation mapping JSON files from cached SAE stats.")
    parser.add_argument("--model-path", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--layer-ids", default="13,14,15", help='Comma-separated, e.g. "13,14,15"')
    parser.add_argument("--select-topk-proportion", type=float, default=0.01)
    parser.add_argument("--lid-use-context-indices-path", type=Path, default=None)
    parser.add_argument("--positive-max-all-by-layer-path", type=Path, default=None)
    parser.add_argument("--mapped-layer-data-path", type=Path, default=None)
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    run(
        model_path=args.model_path,
        layer_ids=_parse_layer_ids(args.layer_ids),
        select_topk_proportion=args.select_topk_proportion,
        lid_use_context_indices_path=args.lid_use_context_indices_path,
        positive_max_all_by_layer_path=args.positive_max_all_by_layer_path,
        mapped_layer_data_path=args.mapped_layer_data_path,
    )
