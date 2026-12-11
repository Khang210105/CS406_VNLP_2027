import numpy as np
from pathlib import Path
from collections import Counter
import random
import csv
import cv2
import importlib.util
import unicodedata

# ==========================================
# 1. CONFIGURATION
# ==========================================

SOURCE_ROOT = Path("../dataset/relabeled_plates")
OUTPUT_ROOT = Path("./recognition/dataset")
PREPROCESS_PATH = Path("./recognition/preprocess.py")

VIEWS = ["view1", "view2", "view3", "view4"]

SPLIT_RATIOS = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1
}

SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(SEED)

# Load preprocess_plate from preprocess.py
spec = importlib.util.spec_from_file_location("preprocess", PREPROCESS_PATH)
preprocess_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocess_module)
preprocess_plate = preprocess_module.preprocess_plate

# Character classes for YOLO character detection
# I J O W Q
CHAR_CLASSES = list("0123456789ABCDĐEFGHKLMNPRSTUVXYZ")

# ==========================================
# 2. SCAN ORIGINAL DATASET
# ==========================================

samples = []

for view in VIEWS:
    view_dir = SOURCE_ROOT / view

    if not view_dir.exists():
        print(f"[WARNING] Missing: {view_dir}")
        continue

    for sample_dir in sorted(view_dir.iterdir()):

        if not sample_dir.is_dir():
            continue

        label_path = sample_dir / "label.txt"

        # # Image has the same filename as its parent folder
        # image_path = None

        # for ext in IMAGE_EXTS:
        #     candidate = sample_dir / f"{sample_dir.name}{ext}"

        #     if candidate.exists():
        #         image_path = candidate
        #         break

        # Find image regardless of its filename
        image_files = [
            p for p in sample_dir.iterdir()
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
            # Chuẩn hóa tên Unicode về NFC để giữ tiếng Việt có dấu nhất quán
            "name": unicodedata.normalize("NFC", sample_dir.name),
            "image": image_path,
            "label": label
        })

print(f"Total valid samples: {len(samples)}")

# ==========================================
# 3. SPLIT INDEPENDENTLY BY VIEW
# ==========================================

splits = {
    "train": [],
    "val": [],
    "test": []
}

for view in VIEWS:

    view_samples = [
        s for s in samples if s["view"] == view
    ]

    random.Random(SEED).shuffle(view_samples)

    n = len(view_samples)

    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    # Keep at least one sample in each split
    if n >= 3:
        n_train = min(n_train, n - 2)
        n_train = max(n_train, 1)
        n_val = max(n_val, 1)

    elif n > 0:
        raise ValueError(
            f"{view} has only {n} samples. "
            "At least 3 are needed for train/val/test."
        )

    splits["train"].extend(view_samples[:n_train])
    splits["val"].extend(
        view_samples[n_train:n_train + n_val]
    )
    splits["test"].extend(
        view_samples[n_train + n_val:]
    )

# ==========================================
# 4. CREATE OUTPUT DIRECTORIES
# ==========================================

for split in splits:

    for model_name in ["yolo26_char", "parseq"]:

        if model_name == "yolo26_char":
            image_dir = OUTPUT_ROOT / model_name / "images" / split
        else:
            image_dir = OUTPUT_ROOT / model_name / "images" / split

        image_dir.mkdir(parents=True, exist_ok=True)

    (OUTPUT_ROOT / "yolo26_char" / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

# ==========================================
# 5. COPY IMAGES AND GENERATE PARSEQ LABELS
# ==========================================

parseq_manifests = {
    "train": [],
    "val": [],
    "test": []
}

split_records = []

for split, split_samples in splits.items():

    for sample in split_samples:

        view = sample["view"]
        name = sample["name"]
        label = sample["label"]

        # Unique filename across all views
        filename = f"{view}__{name}{sample['image'].suffix.lower()}"

        # Preprocess the original image once before saving it to either dataset
        original_image = cv2.imdecode(
            np.fromfile(str(sample["image"]), dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if original_image is None:
            raise ValueError(f"Cannot read image: {sample['image']}")

        processed_image = preprocess_plate(original_image)

        for model_name in ["yolo26_char", "parseq"]:

            destination = (
                OUTPUT_ROOT
                / model_name
                / "images"
                / split
                / filename
            )

            # cv2.imwrite() có thể lỗi với đường dẫn Unicode trên Windows.
            # Dùng imencode + tofile để ghi được tên file có tiếng Việt.
            success, encoded_image = cv2.imencode(
                destination.suffix,
                processed_image
            )

            if not success:
                raise ValueError(f"Cannot encode image: {destination}")

            encoded_image.tofile(str(destination))

        # PARSeq annotation
        # Relative to parseq/images/
        relative_path = f"{split}/{filename}"

        parseq_manifests[split].append(
            f"{relative_path}\t{label}"
        )

        split_records.append({
            "view": view,
            "filename": filename,
            "label": label,
            "split": split
        })

# ==========================================
# 6. SAVE PARSEQ MANIFESTS
# ==========================================

parseq_dir = OUTPUT_ROOT / "parseq"

for split, lines in parseq_manifests.items():

    manifest_path = parseq_dir / f"gt_{split}.txt"

    manifest_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

# ==========================================
# 7. SAVE YOLO CHARACTER CLASSES
# ==========================================

yolo_dir = OUTPUT_ROOT / "yolo26_char"

(yolo_dir / "classes.txt").write_text(
    "\n".join(CHAR_CLASSES),
    encoding="utf-8"
)

# Create YOLO data.yaml
yaml_content = f"""path: {yolo_dir.as_posix()}
train: images/train
val: images/val
test: images/test

nc: {len(CHAR_CLASSES)}
names: {CHAR_CLASSES}
"""

(yolo_dir / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)

# ==========================================
# 8. SAVE SPLIT INFORMATION
# ==========================================

with open(
    OUTPUT_ROOT / "split_info.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["view", "filename", "label", "split"]
    )

    writer.writeheader()
    writer.writerows(split_records)

# ==========================================
# 9. SUMMARY
# ==========================================

print("\n========== DATASET SUMMARY ==========")

for split, split_samples in splits.items():

    print(f"\n{split.upper()}: {len(split_samples)} images")

    counts = Counter(s["view"] for s in split_samples)

    for view in VIEWS:
        print(f"  {view}: {counts[view]}")

print("\nYOLO dataset:", yolo_dir)
print("PARSeq dataset:", parseq_dir)
print("Split information:", OUTPUT_ROOT / "split_info.csv")