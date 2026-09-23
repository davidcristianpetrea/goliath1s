"""Validate the Alpha 1S policy checkpoint and exported C header contract.

This tool is intentionally read-only. It accepts files from the external
alpha1s workspace and does not write to either that workspace or this repo.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    return parser.parse_args()


def load_checkpoint(path: Path) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required to inspect the checkpoint") from exc

    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise SystemExit(
            "This checker requires a PyTorch version supporting weights_only=True"
        ) from exc


def tensor_shape(state: dict, key: str) -> tuple[int, ...]:
    if key not in state:
        raise SystemExit(f"Missing checkpoint tensor: {key}")
    return tuple(int(value) for value in state[key].shape)


def parse_header(path: Path) -> tuple[dict[str, int], dict[str, int], dict[str, list[float]]]:
    if not path.is_file():
        raise SystemExit(f"Header not found: {path}")
    text = path.read_text(encoding="utf-8")
    dimensions = {
        name: int(value)
        for name, value in re.findall(
            r"#define\s+(POLICY_(?:INPUT|HIDDEN|OUTPUT)_DIM)\s+(\d+)", text
        )
    }
    arrays = {}
    values = {}
    for name, rows, cols in re.findall(
        r"static const float\s+(policy_w[123])\[(\d+)\]\[(\d+)\]", text
    ):
        arrays[name] = int(rows) * int(cols)
        body = re.search(
            rf"static const float\s+{name}\[\d+\]\[\d+\]\s*=\s*\{{(.*?)\}};",
            text,
            re.DOTALL,
        )
        values[name] = parse_float_literals(body.group(1)) if body else []
    for name, size in re.findall(
        r"static const float\s+(policy_b[123])\[(\d+)\]", text
    ):
        arrays[name] = int(size)
        body = re.search(
            rf"static const float\s+{name}\[\d+\]\s*=\s*\{{(.*?)\}};",
            text,
            re.DOTALL,
        )
        values[name] = parse_float_literals(body.group(1)) if body else []
    return dimensions, arrays, values


def parse_float_literals(text: str) -> list[float]:
    return [
        float(value.rstrip("fF"))
        for value in re.findall(
            r"[-+]?(?:\d+\.\d+|\d+\.|\.\d+|\d+)(?:[eE][-+]?\d+)?f?",
            text,
        )
    ]


def flattened_tensor(state: dict, key: str) -> list[float]:
    return [float(value) for value in state[key].detach().cpu().reshape(-1).tolist()]


def max_abs_difference(left: Iterable[float], right: Iterable[float]) -> float:
    pairs = list(zip(left, right))
    if not pairs:
        return float("inf")
    return max(abs(a - b) for a, b in pairs)


def main() -> int:
    args = parse_args()
    state = load_checkpoint(args.checkpoint)
    dimensions, arrays, exported_values = parse_header(args.weights)

    expected_dimensions = {
        "POLICY_INPUT_DIM": tensor_shape(state, "actor_mean.0.weight")[1],
        "POLICY_HIDDEN_DIM": tensor_shape(state, "actor_mean.0.weight")[0],
        "POLICY_OUTPUT_DIM": tensor_shape(state, "actor_mean.4.weight")[0],
    }
    expected_arrays = {
        "policy_w1": expected_dimensions["POLICY_HIDDEN_DIM"] * expected_dimensions["POLICY_INPUT_DIM"],
        "policy_b1": expected_dimensions["POLICY_HIDDEN_DIM"],
        "policy_w2": expected_dimensions["POLICY_HIDDEN_DIM"] ** 2,
        "policy_b2": expected_dimensions["POLICY_HIDDEN_DIM"],
        "policy_w3": expected_dimensions["POLICY_OUTPUT_DIM"] * expected_dimensions["POLICY_HIDDEN_DIM"],
        "policy_b3": expected_dimensions["POLICY_OUTPUT_DIM"],
    }

    failures = []
    for key, expected in expected_dimensions.items():
        actual = dimensions.get(key)
        if actual != expected:
            failures.append(f"{key}: header={actual!r}, checkpoint={expected}")
    for key, expected in expected_arrays.items():
        actual = arrays.get(key)
        if actual != expected:
            failures.append(f"{key}: header={actual!r}, expected elements={expected}")

    checkpoint_arrays = {
        "policy_w1": flattened_tensor(state, "actor_mean.0.weight"),
        "policy_b1": flattened_tensor(state, "actor_mean.0.bias"),
        "policy_w2": flattened_tensor(state, "actor_mean.2.weight"),
        "policy_b2": flattened_tensor(state, "actor_mean.2.bias"),
        "policy_w3": flattened_tensor(state, "actor_mean.4.weight"),
        "policy_b3": flattened_tensor(state, "actor_mean.4.bias"),
    }
    for key, expected in checkpoint_arrays.items():
        actual = exported_values.get(key, [])
        if len(actual) != len(expected):
            failures.append(f"{key}: exported values={len(actual)}, checkpoint={len(expected)}")
            continue
        difference = max_abs_difference(actual, expected)
        if difference > 5e-7:
            failures.append(f"{key}: max absolute float difference={difference:.3g}")

    if failures:
        print("FAIL: policy contract mismatch")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("PASS: checkpoint/header dimensions agree")
    print(
        "  architecture: "
        f"{expected_dimensions['POLICY_INPUT_DIM']} -> "
        f"{expected_dimensions['POLICY_HIDDEN_DIM']} -> "
        f"{expected_dimensions['POLICY_HIDDEN_DIM']} -> "
        f"{expected_dimensions['POLICY_OUTPUT_DIM']}"
    )
    print("  verified arrays: " + ", ".join(sorted(expected_arrays)))
    print("  files were read only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
