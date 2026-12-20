import csv
from pathlib import Path

ALL_IMAGES_DIR = Path("./recognition/dataset/all_images")
MANIFEST_FILE = Path("./recognition/dataset/split_manifest.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ["train", "val", "test"]

rows = []
seen_stems = {}
duplicates = []

for split in SPLITS:
    split_dir = ALL_IMAGES_DIR / "images" / split
    if not split_dir.exists():
        print(f"Cảnh báo: Không tìm thấy thư mục {split_dir}")
        continue

    files = sorted(
        p for p in split_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    print(f"Tập {split}: {len(files)} ảnh")

    for p in files:
        if p.stem in seen_stems:
            duplicates.append((p.name, seen_stems[p.stem], split))
        else:
            seen_stems[p.stem] = split

        rows.append({
            "filename": p.name,
            "stem": p.stem,
            "split": split,
            "original_rel_path": p.relative_to(ALL_IMAGES_DIR).as_posix(),
        })

MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
with MANIFEST_FILE.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "stem", "split", "original_rel_path"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nĐã lưu tổng cộng {len(rows)} ảnh vào: {MANIFEST_FILE}")
if duplicates:
    print(f"Cảnh báo: Có {len(duplicates)} tên ảnh (trùng stem) xuất hiện ở nhiều tập:")
    for name, s1, s2 in duplicates[:10]:
        print(f"  - {name}: nằm ở cả '{s1}' và '{s2}'")