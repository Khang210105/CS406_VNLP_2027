import csv
import random
import unicodedata
from pathlib import Path
from collections import Counter

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_VIEWS = ["view1", "view2", "view3", "view4"]
DEFAULT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def split_dataset(
    source_root: Path,
    output_root: Path,
    views: list[str] = DEFAULT_VIEWS,
    split_ratios: dict[str, float] = DEFAULT_RATIOS,
    seed: int = 42,
) -> list[dict]:
    """Chia tập train/val/test độc lập theo từng view và xuất split_info.csv."""
    samples = []

    for view in views:
        view_dir = source_root / view
        if not view_dir.exists():
            print(f"[WARNING] Missing: {view_dir}")
            continue

        for sample_dir in sorted(view_dir.iterdir()):
            if not sample_dir.is_dir():
                continue

            label_path = sample_dir / "label.txt"
            image_files = [
                p for p in sorted(sample_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ]
            image_path = image_files[0] if image_files else None

            if image_path is None or not label_path.exists():
                print(f"[SKIP] Invalid sample: {sample_dir}")
                continue

            label = label_path.read_text(encoding="utf-8-sig").strip()
            if not label:
                print(f"[SKIP] Empty label: {sample_dir}")
                continue

            samples.append({
                "view": view,
                "sample_name": unicodedata.normalize("NFC", sample_dir.name),
                "image_rel_path": image_path.relative_to(source_root).as_posix(),
                "label": label,
            })

    print(f"Total valid samples: {len(samples)}")

    splits = {"train": [], "val": [], "test": []}

    for view in views:
        view_samples = [s for s in samples if s["view"] == view]
        random.Random(seed).shuffle(view_samples)

        n = len(view_samples)
        n_train = int(n * split_ratios["train"])
        n_val = int(n * split_ratios["val"])

        if n >= 3:
            n_train = min(n_train, n - 2)
            n_train = max(n_train, 1)
            n_val = max(n_val, 1)
        elif n > 0:
            raise ValueError(
                f"{view} has only {n} samples. At least 3 are needed for train/val/test."
            )

        splits["train"].extend(view_samples[:n_train])
        splits["val"].extend(view_samples[n_train:n_train + n_val])
        splits["test"].extend(view_samples[n_train + n_val:])

    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for split_name, split_items in splits.items():
        for item in split_items:
            records.append({
                "split": split_name,
                "view": item["view"],
                "sample_name": item["sample_name"],
                "image_rel_path": item["image_rel_path"],
                "label": item["label"],
            })

    split_csv_path = output_root / "split_info.csv"
    with open(split_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "view", "sample_name", "image_rel_path", "label"],
        )
        writer.writeheader()
        writer.writerows(records)

    print("\n========== SPLIT SUMMARY ==========")
    for split_name, split_items in splits.items():
        counts = Counter(s["view"] for s in split_items)
        detail = ", ".join(f"{v}: {counts[v]}" for v in views)
        print(f"  {split_name.upper():<5}: {len(split_items)} images ({detail})")

    return records