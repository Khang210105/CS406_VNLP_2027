from pathlib import Path
import shutil

DEFAULT_VIEWS = ["view1", "view2", "view3", "view4"]


def delete_duplicates(
    dataset_dir: Path,
    views: list[str] = DEFAULT_VIEWS,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Duyệt theo thứ tự view1 -> view4, giữ lại mẫu xuất hiện đầu tiên và xóa các mẫu trùng."""
    seen_labels = set()
    kept_count = 0
    deleted_count = 0

    for view in views:
        view_dir = dataset_dir / view
        if not view_dir.exists():
            continue

        for sample_dir in sorted(view_dir.iterdir()):
            if not sample_dir.is_dir():
                continue

            label_file = sample_dir / "label.txt"
            if not label_file.exists():
                continue

            label = label_file.read_text(encoding="utf-8-sig").strip().upper()
            if not label:
                continue

            if label in seen_labels:
                if dry_run:
                    print(f"[DRY RUN] Sẽ xóa: {sample_dir} (biển số: {label})")
                else:
                    shutil.rmtree(sample_dir)
                    print(f"Đã xóa: {sample_dir} (biển số: {label})")
                deleted_count += 1
            else:
                seen_labels.add(label)
                kept_count += 1

    print(f"[DEDUP] Giữ lại: {kept_count} mẫu | Đã xóa trùng: {deleted_count} mẫu")
    return kept_count, deleted_count


if __name__ == "__main__":
    DATASET_DIR = Path("../dataset/relabeled_plates")
    delete_duplicates(dataset_dir=DATASET_DIR, dry_run=True)  # Đổi thành False để xóa thật