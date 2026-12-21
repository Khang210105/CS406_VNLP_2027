import csv
import unicodedata
from collections import Counter
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_ROOT = Path("./recognition/dataset")
YOLO_DIR = DATASET_ROOT / "kaggle"
PARSEQ_DIR = DATASET_ROOT / "parseq"
SPLIT_CSV = DATASET_ROOT / "split_info.csv"

# Chọn nguồn đếm:
# - "yolo"   : đếm từ nhãn bounding box yolo26_char/labels/{split}/*.txt
# - "parseq" : đếm từ manifest parseq/gt_{split}.txt
# - "csv"    : đếm từ split_info.csv
SOURCE_MODE = "yolo"

SPLITS = ["train", "val", "test"]
EXPORT_CSV = DATASET_ROOT / "char_distribution.csv"

# Bộ 32 ký tự mặc định (bỏ I, J, O, Q, W)
DEFAULT_CLASSES = list("0123456789ABCDĐEFGHKLMNPRSTUVXYZ")
SEPARATORS_TO_IGNORE = {"-", ".", "_", " ", "\t"}


# ==========================================
# 2. CÁC HÀM ĐỌC & ĐẾM KÝ TỰ
# ==========================================

def load_classes() -> list[str]:
    classes_file = YOLO_DIR / "classes.txt"
    if classes_file.exists():
        classes = [
            unicodedata.normalize("NFC", line.strip()).upper()
            for line in classes_file.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if classes:
            return classes
    return DEFAULT_CLASSES


def _count_text_label(
    text: str,
    valid_set: set[str],
    char_counter: Counter,
    unexpected_counter: Counter,
) -> None:
    normalized = unicodedata.normalize("NFC", text.strip()).upper()
    for ch in normalized:
        if ch in valid_set:
            char_counter[ch] += 1
        elif ch not in SEPARATORS_TO_IGNORE:
            unexpected_counter[ch] += 1


def count_from_yolo(classes: list[str]):
    counts = {s: Counter() for s in SPLITS}
    unexpected = {s: Counter() for s in SPLITS}
    num_files = {s: 0 for s in SPLITS}

    for split in SPLITS:
        lbl_dir = YOLO_DIR / "labels" / split
        if not lbl_dir.exists():
            print(f"[WARNING] Không tìm thấy thư mục nhãn: {lbl_dir}")
            continue

        for lbl_path in sorted(lbl_dir.glob("*.txt")):
            if lbl_path.name == "classes.txt":
                continue
            num_files[split] += 1

            for line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls_id = int(parts[0])
                except ValueError:
                    unexpected[split][f"INVALID:{parts[0]}"] += 1
                    continue

                if 0 <= cls_id < len(classes):
                    counts[split][classes[cls_id]] += 1
                else:
                    unexpected[split][f"ID_{cls_id}"] += 1

    return counts, unexpected, num_files


def count_from_parseq(classes: list[str]):
    valid_set = set(classes)
    counts = {s: Counter() for s in SPLITS}
    unexpected = {s: Counter() for s in SPLITS}
    num_files = {s: 0 for s in SPLITS}

    for split in SPLITS:
        gt_file = PARSEQ_DIR / f"gt_{split}.txt"
        if not gt_file.exists():
            print(f"[WARNING] Không tìm thấy file: {gt_file}")
            continue

        for line in gt_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or "\t" not in line:
                continue
            _, label = line.split("\t", 1)
            num_files[split] += 1
            _count_text_label(label, valid_set, counts[split], unexpected[split])

    return counts, unexpected, num_files


def count_from_csv(classes: list[str]):
    valid_set = set(classes)
    counts = {s: Counter() for s in SPLITS}
    unexpected = {s: Counter() for s in SPLITS}
    num_files = {s: 0 for s in SPLITS}

    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {SPLIT_CSV}")

    with open(SPLIT_CSV, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            split = row.get("split", "").strip()
            if split not in counts:
                continue
            num_files[split] += 1
            _count_text_label(row.get("label", ""), valid_set, counts[split], unexpected[split])

    return counts, unexpected, num_files


# ==========================================
# 3. IN BẢNG THỐNG KÊ & XUẤT CSV
# ==========================================

def main() -> None:
    classes = load_classes()
    print(f"Nguồn đếm: {SOURCE_MODE.upper()} | Số class: {len(classes)}")

    if SOURCE_MODE == "yolo":
        counts, unexpected, num_files = count_from_yolo(classes)
    elif SOURCE_MODE == "parseq":
        counts, unexpected, num_files = count_from_parseq(classes)
    elif SOURCE_MODE == "csv":
        counts, unexpected, num_files = count_from_csv(classes)
    else:
        raise ValueError(f"SOURCE_MODE không hợp lệ: {SOURCE_MODE}")

    total_counts = Counter()
    for split in SPLITS:
        total_counts.update(counts[split])

    grand_total = sum(total_counts.values())
    split_totals = {s: sum(counts[s].values()) for s in SPLITS}

    header = f"{'Char':<6}{'Train':>8}{'Val':>8}{'Test':>8}{'Total':>9}{'Ratio (%)':>11}"
    sep = "-" * len(header)
    print("\n" + header)
    print(sep)

    csv_rows = []
    zero_in_split = []

    for ch in classes:
        tr = counts["train"][ch]
        va = counts["val"][ch]
        te = counts["test"][ch]
        tot = total_counts[ch]
        ratio = (tot / grand_total * 100) if grand_total > 0 else 0.0

        print(f"{ch:<6}{tr:>8}{va:>8}{te:>8}{tot:>9}{ratio:>10.2f}%")

        missing = [s for s in SPLITS if counts[s][ch] == 0]
        if missing:
            zero_in_split.append((ch, missing))

        csv_rows.append({
            "char": ch,
            "train": tr,
            "val": va,
            "test": te,
            "total": tot,
            "ratio_pct": round(ratio, 4),
        })

    print(sep)
    print(
        f"{'TOTAL':<6}{split_totals['train']:>8}{split_totals['val']:>8}"
        f"{split_totals['test']:>8}{grand_total:>9}{100.0 if grand_total else 0.0:>10.2f}%"
    )
    print(
        f"{'FILES':<6}{num_files['train']:>8}{num_files['val']:>8}"
        f"{num_files['test']:>8}{sum(num_files.values()):>9}"
    )

    EXPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(EXPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["char", "train", "val", "test", "total", "ratio_pct"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nĐã lưu bảng thống kê tại: {EXPORT_CSV}")

    # Cảnh báo class bị thiếu mẫu hoặc ký tự lạ ngoài 32 class
    if zero_in_split:
        print("\n[CẢNH BÁO] Ký tự có 0 mẫu ở ít nhất 1 tập:")
        for ch, missing in zero_in_split:
            print(f"  - '{ch}': thiếu ở {', '.join(missing)}")

    all_unexpected = Counter()
    for split in SPLITS:
        all_unexpected.update(unexpected[split])
    if all_unexpected:
        print("\n[CẢNH BÁO] Phát hiện ký tự / class_id ngoài danh sách 32 ký tự:")
        for k, v in all_unexpected.most_common():
            print(f"  - {k}: {v} lần")


if __name__ == "__main__":
    main()