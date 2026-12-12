from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_VIEWS = ["view1", "view2", "view3", "view4"]


def rename_dataset(
    dataset_dir: Path,
    views: list[str] = DEFAULT_VIEWS,
    dry_run: bool = False,
) -> int:
    """Đổi tên thư mục mẫu và tệp ảnh bên trong theo cú pháp viewX_00001."""
    total_renamed = 0

    for view in views:
        view_dir = dataset_dir / view
        if not view_dir.exists():
            print(f"[WARNING] Missing: {view_dir}")
            continue

        valid_items = []
        for sample_dir in sorted(view_dir.iterdir()):
            if not sample_dir.is_dir():
                continue

            label_path = sample_dir / "label.txt"
            image_files = [
                p for p in sorted(sample_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ]
            if not label_path.exists() or not image_files:
                print(f"[SKIP] Invalid sample: {sample_dir}")
                continue

            valid_items.append((sample_dir, image_files[0]))

        if dry_run:
            for idx, (sample_dir, img_path) in enumerate(valid_items, start=1):
                new_name = f"{view}_{idx:05d}"
                print(f"  [DRY RUN] {sample_dir.name} -> {new_name}{img_path.suffix.lower()}")
            continue

        # Bước 1: Đổi sang tên tạm để không bị lỗi trùng tên khi chạy lại
        temp_items = []
        for idx, (sample_dir, img_path) in enumerate(valid_items, start=1):
            ext = img_path.suffix.lower()
            tmp_img = sample_dir / f"_tmp_ren_{idx:05d}{ext}"
            img_path.rename(tmp_img)

            tmp_dir = view_dir / f"_tmp_ren_{idx:05d}"
            sample_dir.rename(tmp_dir)
            temp_items.append((idx, tmp_dir, ext))

        # Bước 2: Đổi từ tên tạm sang cú pháp chuẩn viewX_00001
        for idx, tmp_dir, ext in temp_items:
            final_name = f"{view}_{idx:05d}"
            tmp_img = tmp_dir / f"_tmp_ren_{idx:05d}{ext}"
            final_img = tmp_dir / f"{final_name}{ext}"
            tmp_img.rename(final_img)

            final_dir = view_dir / final_name
            tmp_dir.rename(final_dir)
            total_renamed += 1

        print(f"  [{view}] Đã chuẩn hóa {len(valid_items)} mẫu ({view}_00001 -> {view}_{len(valid_items):05d})")

    return total_renamed