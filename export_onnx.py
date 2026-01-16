from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO weights to ONNX.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/yolo11n_trubi/weights/best.pt"),
        help="Path to the trained .pt weights.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version.",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Enable dynamic axes.",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Enable ONNX graph simplification.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.resolve()
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")

    model = YOLO(weights.as_posix())
    model.export(
        format="onnx",
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=args.simplify,
    )

    onnx_path = weights.with_suffix(".onnx")
    onnx_model = onnx.load(onnx_path.as_posix())
    onnx.checker.check_model(onnx_model)
    print(f"ONNX model is valid: {onnx_path}")


if __name__ == "__main__":
    main()
