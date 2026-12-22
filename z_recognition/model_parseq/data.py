"""
Đóng gói dataset PARSeq từ thư mục ảnh + nhãn chuỗi có sẵn (KHÔNG tiền xử lý ảnh)
và nén thành file .zip sẵn sàng upload lên Kaggle.

Đặt file script này tại:
    CS406_VNLP_2027/z_recognition/model_parseq/data.py

Cấu trúc nguồn (mặc định):
    dataset/stratified/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/   (mỗi file .txt chứa sẵn chuỗi biển số, vd: 50AD18473)
        ├── val/
        └── test/

Cấu trúc đầu ra (dataset/parseq_dataset/ và nén ra dataset/parseq_dataset.zip):
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── gt_all.txt            (images/<split>/<ten_file>\t<nhan>)
    └── charset_report.json   (thống kê số mẫu, bảng ký tự & cảnh báo non-ASCII như 'Đ')
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

# Windows terminals can default to cp1252, which cannot print the Vietnamese
# status messages below. Keep script output readable when run locally.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN & TÙY CHỌN
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR / "dataset" / "stratified"
OUT_DIR = SCRIPT_DIR / "dataset" / "parseq_dataset"
ZIP_PATH = SCRIPT_DIR / "dataset" / "parseq_dataset.zip"

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PRECOMPRESSED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# True: xóa OUT_DIR cũ trước khi ghi mới để tránh lẫn file cũ vào file zip
CLEAN_OUT_DIR = True

# True: xuất thêm file zip cho Kaggle
MAKE_ZIP = True
# False: nội dung nằm thẳng ở gốc zip (/kaggle/input/<ten-dataset>/images/train/...)
# True : bọc thêm 1 thư mục parseq_dataset/ ở gốc zip
ZIP_INCLUDE_ROOT_FOLDER = False

# False: giữ nguyên images/ + các file gt*.txt cho nhẹ
# True : đóng gói thêm LMDB từ raw bytes ảnh gốc (cần `pip install lmdb`)
EXPORT_LMDB = False


# ==============================================================================
# HÀM TIỆN ÍCH
# ==============================================================================
def _is_same_or_nested(path_a: Path, path_b: Path) -> bool:
    a, b = path_a.resolve(), path_b.resolve()
    return a == b or a in b.parents or b in a.parents


def _write_lines_lf(path: Path, lines: list[str]) -> None:
    """Ghi file UTF-8 không BOM với xuống dòng '\n' (chuẩn Linux/Kaggle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = ("\n".join(lines) + "\n") if lines else ""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def _write_lmdb_split(lmdb_dir: Path, entries: list[tuple[bytes, str]]) -> bool:
    try:
        import lmdb  # type: ignore
    except ImportError:
        return False

    if lmdb_dir.exists():
        shutil.rmtree(lmdb_dir)
    lmdb_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = sum(len(b) + len(lbl.encode("utf-8")) for b, lbl in entries)
    map_size = max(64 * 1024 * 1024, int(total_bytes * 4))

    env = lmdb.open(str(lmdb_dir), map_size=map_size)
    cache: dict[str, bytes] = {}
    cnt = 1

    def _flush() -> None:
        with env.begin(write=True) as txn:
            for k, v in cache.items():
                txn.put(k.encode("ascii"), v)

    for img_bytes, label in entries:
        cache[f"image-{cnt:09d}"] = img_bytes
        cache[f"label-{cnt:09d}"] = label.encode("utf-8")
        if cnt % 1000 == 0:
            _flush()
            cache.clear()
        cnt += 1

    cache["num-samples"] = str(cnt - 1).encode("ascii")
    _flush()
    env.close()
    return True


def _create_zip_for_kaggle(
    src_out_dir: Path,
    zip_path: Path,
    include_root_folder: bool = False,
) -> tuple[int, float]:
    """
    Nén OUT_DIR sang file zip với đường dẫn POSIX ('/') để giải nén chuẩn trên Kaggle.
    Trả về (số_file, dung_lượng_MB).
    """
    if _is_same_or_nested(src_out_dir, zip_path):
        raise ValueError(
            f"ZIP_PATH ({zip_path}) không được nằm bên trong OUT_DIR ({src_out_dir})."
        )

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    files = sorted(p for p in src_out_dir.rglob("*") if p.is_file())
    root_name = src_out_dir.name

    with zipfile.ZipFile(zip_path, mode="w", allowZip64=True) as zf:
        for file_path in files:
            rel = file_path.relative_to(src_out_dir)
            arcname = f"{root_name}/{rel.as_posix()}" if include_root_folder else rel.as_posix()
            comp_type = (
                zipfile.ZIP_STORED
                if file_path.suffix.lower() in PRECOMPRESSED_EXTS
                else zipfile.ZIP_DEFLATED
            )
            if comp_type == zipfile.ZIP_DEFLATED:
                zf.write(file_path, arcname=arcname, compress_type=comp_type, compresslevel=6)
            else:
                zf.write(file_path, arcname=arcname, compress_type=comp_type)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    return len(files), size_mb


# ==============================================================================
# LUỒNG CHÍNH
# ==============================================================================
def main() -> None:
    if not SRC_DIR.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {SRC_DIR}")
    if _is_same_or_nested(SRC_DIR, OUT_DIR):
        raise ValueError(
            f"SRC_DIR ({SRC_DIR}) và OUT_DIR ({OUT_DIR}) không được trùng hoặc lồng nhau."
        )

    if CLEAN_OUT_DIR and OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    char_counter: Counter[str] = Counter()
    split_counts: dict[str, int] = {}
    all_rel_gt_lines: list[str] = []
    issues: list[dict[str, str]] = []
    lmdb_status: bool | None = None
    found_any_split = False

    print(f"Nguồn : {SRC_DIR}")
    print(f"Đích  : {OUT_DIR}")

    for split in SPLITS:
        src_img_dir = SRC_DIR / "images" / split
        src_lbl_dir = SRC_DIR / "labels" / split

        if not src_img_dir.is_dir() or not src_lbl_dir.is_dir():
            print(f"[{split}] Bỏ qua (thiếu {src_img_dir} hoặc {src_lbl_dir})")
            split_counts[split] = 0
            continue

        found_any_split = True
        dst_img_dir = OUT_DIR / "images" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(
            p for p in src_img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        image_stems = {p.stem for p in img_paths}
        seen_names: set[str] = set()
        split_count = 0
        lmdb_entries: list[tuple[bytes, str]] = []

        for img_path in img_paths:
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                issues.append({"split": split, "file": img_path.name, "reason": "missing_label"})
                continue

            raw_text = lbl_path.read_text(encoding="utf-8-sig")
            label = raw_text.strip()
            if not label:
                issues.append({"split": split, "file": img_path.name, "reason": "empty_label"})
                continue
            if any(ch in label for ch in ("\t", "\n", "\r")):
                issues.append({
                    "split": split,
                    "file": img_path.name,
                    "reason": "label_contains_tab_or_newline",
                    "detail": repr(label),
                })
                continue

            if img_path.name in seen_names:
                issues.append({"split": split, "file": img_path.name, "reason": "duplicate_filename"})
                continue
            seen_names.add(img_path.name)

            # Copy nguyên bản file ảnh gốc (không giải mã, không chỉnh sửa pixel)
            shutil.copy2(img_path, dst_img_dir / img_path.name)

            # Một manifest chung cho cả ba split; notebook lọc theo tiền tố này.
            rel_path = f"images/{split}/{img_path.name}"
            all_rel_gt_lines.append(f"{rel_path}\t{label}")
            split_count += 1
            char_counter.update(label)

            if EXPORT_LMDB:
                lmdb_entries.append((img_path.read_bytes(), label))

        # Kiểm tra file nhãn dư không có ảnh tương ứng
        orphan_labels = [
            p.name for p in sorted(src_lbl_dir.glob("*.txt"))
            if p.stem not in image_stems
        ]
        for name in orphan_labels:
            issues.append({"split": split, "file": name, "reason": "orphan_label_without_image"})

        split_counts[split] = split_count
        extra_msg = f" | nhãn dư: {len(orphan_labels)}" if orphan_labels else ""
        print(f"[{split}] Đã copy {split_count} ảnh + nhãn{extra_msg}")

        if EXPORT_LMDB and split_count:
            lmdb_status = _write_lmdb_split(OUT_DIR / "lmdb" / split, lmdb_entries)

    if not found_any_split:
        raise FileNotFoundError(
            f"Không tìm thấy images/{{train,val,test}} và labels/{{train,val,test}} trong {SRC_DIR}"
        )

    # Ghi file gộp cả 3 tập (images/<split>/<ten_file>\t<nhan>)
    _write_lines_lf(OUT_DIR / "gt_all.txt", all_rel_gt_lines)

    # Ghi báo cáo bảng ký tự & lỗi (nếu có)
    sorted_chars = sorted(char_counter.keys())
    non_ascii = [c for c in sorted_chars if ord(c) > 127]
    report = {
        "source_dir": str(SRC_DIR),
        "counts": split_counts,
        "total_samples": sum(split_counts.values()),
        "num_unique_chars": len(sorted_chars),
        "charset": "".join(sorted_chars),
        "non_ascii_chars": non_ascii,
        "char_counts": {c: int(char_counter[c]) for c in sorted_chars},
        "lmdb_created": bool(lmdb_status),
        "issues_count": len(issues),
        "issues": issues,
    }
    (OUT_DIR / "charset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n========== HOÀN TẤT ĐÓNG GÓI ==========")
    print(f"Tổng số mẫu    : train={split_counts['train']} | val={split_counts['val']} | test={split_counts['test']} (tổng={sum(split_counts.values())})")
    print(f"Charset ({len(sorted_chars)}): {''.join(sorted_chars)}")
    if non_ascii:
        print(f"[LƯU Ý] Có ký tự ngoài ASCII {non_ascii} — nhớ khai báo trong charset khi train PARSeq!")
    if issues:
        print(f"[CẢNH BÁO] Phát hiện {len(issues)} vấn đề (xem mục 'issues' trong charset_report.json).")
    if EXPORT_LMDB and not lmdb_status:
        print("[LMDB] Máy chưa cài gói `lmdb` nên đã bỏ qua bước tạo LMDB (chạy `pip install lmdb` nếu cần).")

    if MAKE_ZIP:
        n_files, size_mb = _create_zip_for_kaggle(
            OUT_DIR, ZIP_PATH, include_root_folder=ZIP_INCLUDE_ROOT_FOLDER
        )
        print(f"File zip Kaggle: {ZIP_PATH} ({n_files} file, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
