from __future__ import annotations

import random
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def write_list(path: Path, items: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.as_posix())
            f.write("\n")


def ensure_empty_labels(images: list[Path], labels_dir: Path) -> None:
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img in images:
        label_path = labels_dir / f"{img.stem}.txt"
        if not label_path.exists():
            label_path.write_text("", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    train_root = root / "trubi_train"
    train_images = train_root / "images"
    public_images = root / "trubi_public_test" / "public_test" / "images"

    all_images = sorted(
        [p for p in train_images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not all_images:
        raise SystemExit("No training images found.")

    rng = random.Random(42)
    rng.shuffle(all_images)
    split_idx = int(0.8 * len(all_images))
    train_list = all_images[:split_idx]
    val_list = all_images[split_idx:]

    runs_dir = root / "runs"
    run_name = "yolo11n_trubi"
    predict_name = "predict_public"
    submission_dir = root / "submission"
    for path in [
        runs_dir / run_name,
        runs_dir / predict_name,
        submission_dir,
        root / "splits",
        root / "trubi_data.yaml",
        train_root / "labels.cache",
    ]:
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

    splits_dir = root / "splits"
    train_txt = splits_dir / "train.txt"
    val_txt = splits_dir / "val.txt"
    write_list(train_txt, train_list)
    write_list(val_txt, val_list)

    data_yaml = root / "trubi_data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {train_root.as_posix()}",
                f"train: {train_txt.as_posix()}",
                f"val: {val_txt.as_posix()}",
                "nc: 1",
                "names: [tube]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolo11n.pt")
    train_results = model.train(
        data=data_yaml.as_posix(),
        epochs=50,
        imgsz=640,
        batch=-1,
        device=device,
        project=runs_dir.as_posix(),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

    best_weights = Path(train_results.save_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = Path(train_results.save_dir) / "weights" / "last.pt"

    model = YOLO(best_weights.as_posix())
    model.predict(
        source=public_images.as_posix(),
        save_txt=True,
        save_conf=False,
        imgsz=640,
        device=device,
        project=runs_dir.as_posix(),
        name=predict_name,
        exist_ok=True,
        verbose=True,
    )

    pred_labels = runs_dir / predict_name / "labels"
    submission_labels = submission_dir / "labels"
    submission_labels.mkdir(parents=True, exist_ok=True)

    pred_files = list(pred_labels.glob("*.txt")) if pred_labels.exists() else []
    for src in pred_files:
        shutil.copy2(src, submission_labels / src.name)

    public_list = sorted(
        [p for p in public_images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    ensure_empty_labels(public_list, submission_labels)

    zip_path = root / "submission.zip"
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", submission_dir)


if __name__ == "__main__":
    main()
