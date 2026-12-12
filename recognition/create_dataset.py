import cv2
import shutil
import numpy as np
import importlib.util
from pathlib import Path

from delete_duplicates import delete_duplicates
from rename_dataset import rename_dataset
from split_dataset import split_dataset

# ==========================================
# 1. CONFIGURATION
# ==========================================

RAW_SOURCE_ROOT = Path("./dataset/relabeled_plates")       # Thư mục gốc (chỉ đọc, không đụng tới)
OUTPUT_ROOT = Path("./recognition/dataset")
WORK_SOURCE_ROOT = OUTPUT_ROOT / "relabeled_plates"         # Bản sao làm việc nằm trong ./recognition/dataset
PREPROCESS_PATH = Path("./recognition/preprocess.py")

VIEWS = ["view1", "view2", "view3", "view4"]
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42

DRY_RUN_DEDUP = False     # False: xóa trùng trên bản sao; True: chỉ in thử
CLEAN_OLD_OUTPUT = True   # Xóa bản sao & các folder parseq, yolo26_char cũ trước khi chạy mới

# 32 character classes (bỏ I, J, O, Q, W)
CHAR_CLASSES = list("0123456789ABCDĐEFGHKLMNPRSTUVXYZ")


def _load_preprocess_fn(preprocess_path: Path):
    spec = importlib.util.spec_from_file_location("preprocess", preprocess_path)
    preprocess_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preprocess_module)
    return preprocess_module.preprocess_plate


# ==========================================
# 2. MAIN PIPELINE
# ==========================================

def create_dataset() -> None:
    if not RAW_SOURCE_ROOT.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục gốc: {RAW_SOURCE_ROOT}")

    # Bước 1: Copy nguyên vẹn thư mục gốc sang ./recognition/dataset/relabeled_plates
    print("========== [1/5] COPY SOURCE TO WORKING DIR ==========")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if WORK_SOURCE_ROOT.exists():
        shutil.rmtree(WORK_SOURCE_ROOT)
    shutil.copytree(RAW_SOURCE_ROOT, WORK_SOURCE_ROOT)
    print(f"Đã copy: {RAW_SOURCE_ROOT} -> {WORK_SOURCE_ROOT}")

    # Bước 2: Xóa ảnh trùng trên bản sao
    print("\n========== [2/5] DELETE DUPLICATES ==========")
    delete_duplicates(
        dataset_dir=WORK_SOURCE_ROOT,
        views=VIEWS,
        dry_run=DRY_RUN_DEDUP,
    )

    # Bước 3: Chuẩn hóa tên theo cú pháp viewX_00001 trên bản sao
    print("\n========== [3/5] RENAME DATASET ==========")
    rename_dataset(
        dataset_dir=WORK_SOURCE_ROOT,
        views=VIEWS,
        dry_run=False,
    )

    # Bước 4: Chia tập train / val / test (8 / 1 / 1) từ bản sao
    print("\n========== [4/5] SPLIT DATASET ==========")
    records = split_dataset(
        source_root=WORK_SOURCE_ROOT,
        output_root=OUTPUT_ROOT,
        views=VIEWS,
        split_ratios=SPLIT_RATIOS,
        seed=SEED,
    )

    # Bước 5: Tiền xử lý & xuất đồng thời cho PARSeq và YOLO
    print("\n========== [5/5] PREPROCESS & BUILD DATASETS ==========")
    preprocess_plate = _load_preprocess_fn(PREPROCESS_PATH)

    parseq_dir = OUTPUT_ROOT / "parseq"
    yolo_dir = OUTPUT_ROOT / "yolo26_char"
    splits = ["train", "val", "test"]

    if CLEAN_OLD_OUTPUT:
        for folder in (parseq_dir, yolo_dir):
            if folder.exists():
                shutil.rmtree(folder)

    for split in splits:
        (parseq_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    parseq_manifests = {split: [] for split in splits}

    for row in records:
        split = row["split"]
        view = row["view"]
        sample_name = row["sample_name"]
        label = row["label"]
        src_img_path = WORK_SOURCE_ROOT / row["image_rel_path"]

        ext = src_img_path.suffix.lower()
        filename = f"{sample_name}{ext}" if sample_name.startswith(f"{view}_") else f"{view}_{sample_name}{ext}"

        original_image = cv2.imdecode(
            np.fromfile(str(src_img_path), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if original_image is None:
            raise ValueError(f"Cannot read image: {src_img_path}")

        processed_image = preprocess_plate(original_image)

        for base_dir in (parseq_dir, yolo_dir):
            dest_path = base_dir / "images" / split / filename
            success, encoded_image = cv2.imencode(ext, processed_image)
            if not success:
                raise ValueError(f"Cannot encode image: {dest_path}")
            encoded_image.tofile(str(dest_path))

        parseq_manifests[split].append(f"{split}/{filename}\t{label}")

    # Lưu manifest cho PARSeq
    for split, lines in parseq_manifests.items():
        manifest_path = parseq_dir / f"gt_{split}.txt"
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Lưu classes.txt và data.yaml cho YOLO
    (yolo_dir / "classes.txt").write_text("\n".join(CHAR_CLASSES) + "\n", encoding="utf-8")

    names_yaml = "\n".join(f"  {idx}: '{cls}'" for idx, cls in enumerate(CHAR_CLASSES))
    yaml_content = f"""path: {yolo_dir.as_posix()}
train: images/train
val: images/val
test: images/test

nc: {len(CHAR_CLASSES)}
names:
{names_yaml}
"""
    (yolo_dir / "data.yaml").write_text(yaml_content, encoding="utf-8")

    # Kiểm tra chéo đảm bảo 2 dataset giống hệt nhau về split
    print("\n========== VERIFY SPLIT CONSISTENCY ==========")
    for split in splits:
        parseq_files = sorted(p.name for p in (parseq_dir / "images" / split).iterdir())
        yolo_files = sorted(p.name for p in (yolo_dir / "images" / split).iterdir())
        assert parseq_files == yolo_files, f"Lệch danh sách ảnh ở tập {split}!"
        print(f"  [{split.upper():<5}] Khớp 100%: {len(yolo_files)} ảnh")

    print("\nWorking copy  :", WORK_SOURCE_ROOT)
    print("PARSeq dataset:", parseq_dir)
    print("YOLO dataset  :", yolo_dir)
    print("Split CSV     :", OUTPUT_ROOT / "split_info.csv")


if __name__ == "__main__":
    create_dataset()