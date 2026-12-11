from pathlib import Path
import shutil

DRY_RUN = True  # Đổi thành False để xóa thật

DATASET_DIR = Path("../dataset/relabeled_plates")

seen_labels = set()
kept_count = 0
deleted_count = 0

for i in range(1, 5):
    view_dir = DATASET_DIR / f"view{i}"
    if not view_dir.exists():
        continue

    # Dùng sorted() để thứ tự duyệt ổn định, luôn giữ lại mẫu đầu tiên
    for file in sorted(view_dir.rglob("label.txt")):
        label = file.read_text(encoding="utf-8").strip().upper()
        if not label:
            continue

        if label in seen_labels:
            sample_dir = file.parent
            if DRY_RUN:
                print(f"[DRY RUN] Sẽ xóa: {sample_dir} (biển số: {label})")
            else:
                shutil.rmtree(sample_dir)
                print(f"Đã xóa: {sample_dir} (biển số: {label})")
            deleted_count += 1
        else:
            seen_labels.add(label)
            kept_count += 1

print("-" * 45)
print(f"Giữ lại: {kept_count} mẫu (unique)")
print(f"{'Sẽ xóa' if DRY_RUN else 'Đã xóa'}: {deleted_count} mẫu trùng lặp")