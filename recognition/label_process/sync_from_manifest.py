import csv
import shutil
from pathlib import Path

ALL_IMAGES_DIR = Path("./recognition/dataset/all_images")
MANIFEST_FILE = Path("./recognition/dataset/split_manifest.csv")
AUTO_DIRS = [
    Path("./recognition/auto_labeled/high_conf"),
    Path("./recognition/auto_labeled/need_review"),
]
KAGGLE_DIR = Path("./recognition/dataset/kaggle")  # Kiểm tra lại đường dẫn này cho khớp trên máy bạn

BACKUP_DIR = Path("./_backup_old_labels")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ["train", "val", "test"]

# True = ghi đè nhãn cũ nếu nội dung khác (có tự động backup)
OVERWRITE_EXISTING = True


def count_split(root_dir):
    return {
        s: (
            len([p for p in (root_dir / "images" / s).glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
            if (root_dir / "images" / s).exists() else 0,
            len([p for p in (root_dir / "labels" / s).glob("*.txt") if p.stem != "classes"])
            if (root_dir / "labels" / s).exists() else 0,
        )
        for s in SPLITS
    }


def sync_pair(img_src, lbl_src, root_dir, tag, split):
    img_dst = root_dir / "images" / split / img_src.name
    lbl_dst = root_dir / "labels" / split / lbl_src.name
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    lbl_dst.parent.mkdir(parents=True, exist_ok=True)

    # Luôn copy ảnh nếu bên đích chưa có
    img_copied = False
    if img_src.resolve() != img_dst.resolve() and not img_dst.exists():
        shutil.copy2(img_src, img_dst)
        img_copied = True

    if not lbl_dst.exists():
        if lbl_src.resolve() != lbl_dst.resolve():
            shutil.copy2(lbl_src, lbl_dst)
        return "new", img_copied

    src_text = lbl_src.read_text(encoding="utf-8-sig", errors="replace").strip()
    dst_text = lbl_dst.read_text(encoding="utf-8-sig", errors="replace").strip()
    if src_text == dst_text:
        return "same", img_copied

    if not OVERWRITE_EXISTING or lbl_src.resolve() == lbl_dst.resolve():
        return "skipped", img_copied

    # Backup file nhãn cũ trước khi ghi đè
    bk_path = BACKUP_DIR / tag / split / lbl_src.name
    bk_path.parent.mkdir(parents=True, exist_ok=True)
    if not bk_path.exists():
        shutil.copy2(lbl_dst, bk_path)

    shutil.copy2(lbl_src, lbl_dst)
    if img_src.resolve() != img_dst.resolve():
        shutil.copy2(img_src, img_dst)
        img_copied = True
    return "overwritten", img_copied


if not MANIFEST_FILE.exists():
    raise FileNotFoundError(f"Chưa thấy manifest: {MANIFEST_FILE.resolve()}")

print("KAGGLE_DIR    :", KAGGLE_DIR.resolve())
print("ALL_IMAGES_DIR:", ALL_IMAGES_DIR.resolve())
print("Trước đồng bộ (ảnh, nhãn):")
print("  Kaggle    :", count_split(KAGGLE_DIR))
print("  all_images:", count_split(ALL_IMAGES_DIR))

if KAGGLE_DIR.resolve() == ALL_IMAGES_DIR.resolve():
    raise ValueError("KAGGLE_DIR và ALL_IMAGES_DIR đang trỏ trùng nhau! Hãy sửa lại trước khi chạy.")

by_filename, by_stem = {}, {}
with MANIFEST_FILE.open("r", newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if row["split"] in SPLITS:
            by_filename[row["filename"]] = row["split"]
            by_stem[row["stem"]] = row["split"]

stats = {
    "kaggle": {"new": 0, "overwritten": 0, "same": 0, "skipped": 0, "img_copied": 0},
    "all_images": {"new": 0, "overwritten": 0, "same": 0, "skipped": 0, "img_copied": 0},
}
missing_labels, unmatched = [], []
seen = set()

for folder in AUTO_DIRS:
    img_dir, lbl_dir = folder / "images", folder / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        print(f"Bỏ qua thư mục thiếu images/labels: {folder.resolve()}")
        continue

    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        if img_path.name in seen:
            continue
        seen.add(img_path.name)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels.append(img_path.name)
            continue

        split = by_filename.get(img_path.name) or by_stem.get(img_path.stem)
        if not split:
            unmatched.append(img_path.name)
            continue

        for tag, root_dir in [("kaggle", KAGGLE_DIR), ("all_images", ALL_IMAGES_DIR)]:
            status, img_copied = sync_pair(img_path, lbl_path, root_dir, tag, split)
            stats[tag][status] += 1
            if img_copied:
                stats[tag]["img_copied"] += 1

print("\n=== KẾT QUẢ ===")
print("Kaggle    :", stats["kaggle"])
print("all_images:", stats["all_images"])
print("\nSau đồng bộ (ảnh, nhãn):")
print("  Kaggle    :", count_split(KAGGLE_DIR))
print("  all_images:", count_split(ALL_IMAGES_DIR))
if missing_labels:
    print(f"- Thiếu file .txt: {len(missing_labels)} ảnh")
if unmatched:
    print(f"- Không khớp manifest: {len(unmatched)} ảnh")
if stats["kaggle"]["overwritten"] or stats["all_images"]["overwritten"]:
    print(f"- Đã backup toàn bộ nhãn cũ bị ghi đè tại: {BACKUP_DIR.resolve()}")