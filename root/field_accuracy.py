"""
Field-level document accuracy (predicted JSON vs ground truth).

Implements the OCR Engine accuracy framework:
  1. Flatten JSON to leaf paths; evaluate fields where ground truth is not null.
  2. Normalize text, numbers, and dates before comparison.
  3. Per-field similarity s_f in [0, 1] (missing prediction -> 0, exact match -> 1,
     otherwise Levenshtein-based partial credit).
  4. Document accuracy (%) = (sum(w_f * s_f) / sum(w_f)) * 100.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "field_weights.json"

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m-%d-%Y",
    "%m/%d/%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
)


def flatten_json(
    data: Any,
    prefix: str = "",
    *,
    _record_level: bool | None = None,
) -> dict[str, Any]:
    """Flatten nested dicts/lists into dot-indexed leaf paths."""
    if _record_level is None:
        _record_level = _should_unwrap_records(data)
    if _record_level and prefix == "":
        unwrapped = _unwrap_single_record(data)
        if unwrapped is not data:
            return flatten_json(unwrapped, prefix="", _record_level=False)

    flat: dict[str, Any] = {}

    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if _is_branch(value):
                flat.update(flatten_json(value, path, _record_level=False))
            else:
                flat[path] = value
    elif isinstance(data, list):
        if not data:
            if prefix:
                flat[prefix] = data
        else:
            for index, item in enumerate(data):
                path = f"{prefix}.{index}" if prefix else str(index)
                if _is_branch(item):
                    flat.update(flatten_json(item, path, _record_level=False))
                else:
                    flat[path] = item
    elif prefix:
        flat[prefix] = data

    return flat


def _is_branch(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, list):
        return bool(value)
    return False


def _should_unwrap_records(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and "records" in data
        and isinstance(data.get("records"), list)
        and len(data["records"]) == 1
        and isinstance(data["records"][0], dict)
    )


def _unwrap_single_record(data: Any) -> Any:
    if _should_unwrap_records(data):
        return data["records"][0]
    return data


def _is_null(value: Any) -> bool:
    return value is None


def _try_parse_number(text: str) -> int | float | None:
    cleaned = text.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        if re.fullmatch(r"-?\d+", cleaned):
            return int(cleaned)
        if re.fullmatch(r"-?\d+(\.\d+)?", cleaned):
            number = float(cleaned)
            if number.is_integer():
                return int(number)
            return number
    except ValueError:
        return None
    return None


def _format_number(value: int | float) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return format(float(value), "g")


def _try_normalize_date(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(stripped, fmt)
            return parsed.date().isoformat()
        except ValueError:
            continue
    iso_match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", stripped)
    if iso_match:
        return stripped
    return None


def normalize_value(value: Any) -> str | None:
    """Normalize a leaf value for comparison (text, numbers, dates)."""
    if _is_null(value):
        return None

    if isinstance(value, bool):
        return str(value).lower()

    if isinstance(value, int):
        return _format_number(value)

    if isinstance(value, float):
        return _format_number(value)

    if not isinstance(value, str):
        return normalize_value(str(value))

    text = value.strip()
    if not text:
        return ""

    number = _try_parse_number(text)
    if number is not None:
        return normalize_value(number)

    date_value = _try_normalize_date(text)
    if date_value is not None:
        return date_value

    return text


def levenshtein_distance(left: str, right: str) -> int:
    """Classic Wagner-Fischer edit distance."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (left_char != right_char)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def field_similarity(ground_truth_value: Any, predicted_value: Any) -> float:
    """
    Similarity score s_f in [0, 1] for one field.

    - Predicted missing/null -> 0
    - Normalized values equal -> 1
    - Otherwise -> max(0, 1 - edit_distance / len(ground_truth))
    """
    if _is_null(predicted_value):
        return 0.0

    norm_gt = normalize_value(ground_truth_value)
    norm_pred = normalize_value(predicted_value)

    if norm_gt is None:
        return 0.0
    if norm_pred is None:
        return 0.0
    if norm_gt == norm_pred:
        return 1.0

    distance = levenshtein_distance(norm_pred, norm_gt)
    gt_len = len(norm_gt)
    if gt_len == 0:
        return 1.0 if len(norm_pred) == 0 else 0.0
    return max(0.0, 1.0 - distance / gt_len)


def load_field_weights(weights_path: str | Path | None = None) -> dict[str, Any]:
    """Load field weights config; falls back to default weight of 1."""
    path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
    if not path.exists():
        return {"default_weight": 1.0, "fields": {}}

    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    return {
        "default_weight": float(data.get("default_weight", 1)),
        "fields": {str(k): float(v) for k, v in (data.get("fields") or {}).items()},
    }


def _weight_for_field(path: str, weights_config: Mapping[str, Any]) -> float:
    field_weights = weights_config.get("fields") or {}
    if path in field_weights:
        return float(field_weights[path])
    return float(weights_config.get("default_weight", 1.0))


def evaluate_fields(
    ground_truth: Mapping[str, Any] | Any,
    predicted: Mapping[str, Any] | Any,
    *,
    weights_path: str | Path | None = None,
    weights_config: Mapping[str, Any] | None = None,
    record_level: bool = True,
) -> dict[str, Any]:
    """
    Compare predicted JSON to ground truth and return per-field + document scores.
    """
    if weights_config is None:
        weights_config = load_field_weights(weights_path)

    gt_flat = flatten_json(ground_truth) if record_level else flatten_json(
        ground_truth, _record_level=False
    )
    pred_flat = flatten_json(predicted) if record_level else flatten_json(
        predicted, _record_level=False
    )

    evaluated_paths = sorted(path for path, value in gt_flat.items() if not _is_null(value))

    field_results = []
    weighted_sum = 0.0
    weight_sum = 0.0

    for path in evaluated_paths:
        gt_value = gt_flat[path]
        pred_value = pred_flat.get(path)
        score = field_similarity(gt_value, pred_value)
        weight = _weight_for_field(path, weights_config)
        weighted_score = weight * score
        weighted_sum += weighted_score
        weight_sum += weight

        field_results.append({
            "field_path": path,
            "weight": weight,
            "ground_truth": gt_value,
            "predicted": pred_value,
            "similarity_score": round(score, 4),
            "weighted_score": round(weighted_score, 4),
        })

    if weight_sum > 0:
        accuracy_percent = (weighted_sum / weight_sum) * 100.0
    else:
        accuracy_percent = 0.0

    return {
        "accuracy_percent": round(accuracy_percent, 2),
        "weighted_sum": round(weighted_sum, 4),
        "weight_sum": round(weight_sum, 4),
        "field_count": len(evaluated_paths),
        "fields": field_results,
    }


def evaluate_from_files(
    ground_truth_path: str | Path,
    predicted_path: str | Path,
    *,
    weights_path: str | Path | None = None,
    record_level: bool = True,
) -> dict[str, Any]:
    """Load JSON files and evaluate document accuracy."""
    with open(ground_truth_path, encoding="utf-8") as handle:
        ground_truth = json.load(handle)
    with open(predicted_path, encoding="utf-8") as handle:
        predicted = json.load(handle)

    result = evaluate_fields(
        ground_truth,
        predicted,
        weights_path=weights_path,
        record_level=record_level,
    )
    result["ground_truth_path"] = str(ground_truth_path)
    result["predicted_path"] = str(predicted_path)
    return result


def _demo_example() -> dict[str, Any]:
    """Execution example from the accuracy specification (Section 4)."""
    ground_truth = {
        "invoice_number": "INV-901",
        "gcv": {"value": 4500},
        "gstin": "07AAAAA111",
    }
    predicted = {
        "invoice_number": "INV-901",
        "gcv": {"value": 4590},
    }
    weights = {
        "default_weight": 1.0,
        "fields": {
            "invoice_number": 3.0,
            "gcv.value": 3.0,
            "gstin": 3.0,
        },
    }
    return evaluate_fields(ground_truth, predicted, weights_config=weights, record_level=False)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate mapped OCR JSON against ground truth."
    )
    parser.add_argument("--ground-truth", "-g", required=False, help="Ground truth JSON path")
    parser.add_argument("--predicted", "-p", required=False, help="Predicted JSON path")
    parser.add_argument("--weights", "-w", default=None, help="Field weights JSON path")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in specification example (expect 58.33%%)",
    )
    parser.add_argument(
        "--no-record-unwrap",
        action="store_true",
        help="Compare full document paths (do not unwrap records[0])",
    )
    args = parser.parse_args()

    if args.demo:
        result = _demo_example()
        print(json.dumps(result, indent=2))
        return

    if not args.ground_truth or not args.predicted:
        parser.error("Provide --ground-truth and --predicted, or use --demo.")

    result = evaluate_from_files(
        args.ground_truth,
        args.predicted,
        weights_path=args.weights,
        record_level=not args.no_record_unwrap,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
