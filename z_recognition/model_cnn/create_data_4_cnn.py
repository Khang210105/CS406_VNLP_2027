import csv
import json
import random
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# ==========================================
# 1. CẤU HÌNH (CONFIGURATION)
# ==========================================

ALL_IMAGES_DIR = Path("./recognition/dataset/all_images")     # Thư mục nguồn chứa ảnh biển số + nhãn YOLO (.txt)
OUTPUT_DIR = Path("./recognition/dataset/cnn_chars")          # Thư mục đầu ra cho CNN (ImageFolder: train/val/test/<char>/)

# Đường dẫn file classes.txt (để None sẽ tự dò trong all_images/, all_images/labels/, yolo26_char/)
CLASSES_FILE = None

# Bộ 32 ký tự mặc định dùng để GIẢI MÃ class_id trong file nhãn .txt (bỏ I, J, O, Q, W)
# Lưu ý: Kể cả khi dataset không có chữ 'Đ', VẪN giữ nguyên bộ 32 ký tự nếu nhãn gốc đánh số E=15..Z=31!
# Chỉ bỏ 'Đ' khỏi dòng này nếu bước kiểm tra đầu ra báo nhãn gốc thực sự đánh số E=14..Z=30 (31 class).
DEFAULT_CLASSES = list("0123456789ABCDĐEFGHKLMNPRSTUVXYZ")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Tỷ lệ chia tập (tổng phải bằng 1.0)
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42

# Chế độ chia tập:
# - "stratified": Cắt toàn bộ ký tự -> trộn ngẫu nhiên TRONG TỪNG CLASS -> chia 8/1/1
#                 (Khuyến nghị: đảm bảo class ít mẫu vẫn có mặt đều ở cả 3 tập)
# - "random"    : Cắt toàn bộ ký tự -> trộn ngẫu nhiên TOÀN BỘ -> chia 8/1/1
# - "by_plate"  : Chia 8/1/1 theo từng ảnh biển số gốc rồi mới cắt (tránh rò rỉ ký tự cùng biển giữa train/val/test)
SPLIT_MODE = "stratified"

# Cấu hình cắt ảnh ký tự
PADDING_PX = 2                # Đệm thêm số pixel mỗi cạnh để tránh cắt lẹm nét chữ (đặt 0 nếu muốn cắt sát bbox)
MIN_BOX_SIZE = 4              # Bỏ qua bbox lỗi có chiều rộng hoặc cao < MIN_BOX_SIZE (pixel)
OUTPUT_EXT = ".png"           # ".png" (không suy hao chất lượng) hoặc ".jpg"
RESIZE_TO = None              # None: giữ nguyên kích thước crop; hoặc (width, height), vd (32, 64)

# Xử lý class 0 mẫu (ví dụ 'Đ' khi không có trong dataset)
DROP_EMPTY_CLASSES = True     # True: không tạo thư mục rỗng (tránh lỗi ImageFolder crash)
KEEP_EMPTY_IN_REPORT = True   # True: vẫn hiện dòng class 0 mẫu trong bảng in & char_distribution.csv cho minh bạch
PRINT_LABEL_ID_CHECK = True   # True: tự động kiểm tra bộ class_id 31 hay 32 ngay trong script

# Tùy chọn tên thư mục & xuất báo cáo
CLEAN_OLD_OUTPUT = True       # Xóa OUTPUT_DIR cũ trước khi tạo mới
USE_SAFE_FOLDER_NAMES = False # True: đổi tên thư mục 'Đ' -> 'DD' (dùng nếu thư viện cũ lỗi đường dẫn Unicode)
SAFE_FOLDER_MAP = {"Đ": "DD"}
SAVE_BAR_CHART = True         # Vẽ biểu đồ phân bố char_distribution.png (nếu máy có cài matplotlib)


# ==========================================
# 2. CÁC HÀM HỖ TRỢ
# ==========================================

def validate_config() -> None:
    total_ratio = sum(SPLIT_RATIOS.values())
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Tổng SPLIT_RATIOS phải bằng 1.0, hiện tại là {total_ratio:.6f}")
    if SPLIT_MODE not in {"stratified", "random", "by_plate"}:
        raise ValueError(f"SPLIT_MODE không hợp lệ: {SPLIT_MODE}. Chọn 'stratified', 'random' hoặc 'by_plate'.")
    if OUTPUT_EXT.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
        raise ValueError(f"OUTPUT_EXT không hợp lệ: {OUTPUT_EXT}")


def load_classes(all_images_dir: Path, custom_classes_file: Path | None = None) -> list[str]:
    candidates = []
    if custom_classes_file is not None:
        candidates.append(Path(custom_classes_file))
    candidates.extend([
        all_images_dir / "classes.txt",
        all_images_dir / "labels" / "classes.txt",
        all_images_dir.parent / "yolo26_char" / "classes.txt",
    ])

    for path in candidates:
        if path.exists():
            classes = [
                unicodedata.normalize("NFC", line.strip()).upper()
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            if classes:
                print(f"[INFO] Đọc danh sách {len(classes)} class từ: {path}")
                return classes

    print(f"[INFO] Không thấy classes.txt, dùng bộ mặc định {len(DEFAULT_CLASSES)} class.")
    return DEFAULT_CLASSES.copy()


def class_to_folder_name(ch: str) -> str:
    if USE_SAFE_FOLDER_NAMES and ch in SAFE_FOLDER_MAP:
        return SAFE_FOLDER_MAP[ch]
    return ch


def read_image_unicode(img_path: Path) -> np.ndarray | None:
    data = np.fromfile(str(img_path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image_unicode(dest_path: Path, img: np.ndarray, ext: str) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(ext, img)
    if not success:
        raise ValueError(f"Không thể mã hóa ảnh: {dest_path}")
    encoded.tofile(str(dest_path))


def find_image_label_pairs(all_images_dir: Path) -> tuple[list[tuple[Path, Path]], list[Path]]:
    """Hỗ trợ cả 2 cấu trúc thư mục all_images:
    1. Cấu trúc phẳng: all_images/anh1.jpg + all_images/anh1.txt
    2. Cấu trúc YOLO  : all_images/images/anh1.jpg + all_images/labels/anh1.txt
    """
    images_subdir = all_images_dir / "images"
    labels_subdir = all_images_dir / "labels"
    use_yolo_layout = images_subdir.is_dir() and labels_subdir.is_dir()

    pairs = []
    missing_labels = []

    if use_yolo_layout:
        print("[INFO] Phát hiện cấu trúc thư mục con: images/ & labels/")
        for img_path in sorted(images_subdir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = img_path.relative_to(images_subdir)
            lbl_path = (labels_subdir / rel).with_suffix(".txt")
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))
            else:
                missing_labels.append(img_path)
    else:
        print(f"[INFO] Phát hiện cấu trúc thư mục phẳng: {all_images_dir}")
        for img_path in sorted(all_images_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_path = img_path.with_suffix(".txt")
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))
            else:
                missing_labels.append(img_path)

    return pairs, missing_labels


def inspect_label_ids(pairs: list[tuple[Path, Path]], classes: list[str]) -> None:
    """Tự động kiểm tra các class_id thực tế trong file nhãn .txt (31 vs 32 class, kiểm tra 'Đ')."""
    print("\n---------- [KIỂM TRA NHÃN .TXT: 31 vs 32 CLASS] ----------")
    id_counts = Counter()
    first_img_for_id: dict[int, Path] = {}

    for img_path, lbl_path in pairs:
        for line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.strip().split()
            if len(parts) != 5 or not parts[0].isdigit():
                continue
            cls_id = int(parts[0])
            id_counts[cls_id] += 1
            first_img_for_id.setdefault(cls_id, img_path)

    if not id_counts:
        print("[CẢNH BÁO] Không tìm thấy class_id hợp lệ nào trong các file nhãn .txt.")
        return

    min_id, max_id = min(id_counts), max(id_counts)
    expected_range = range(len(classes))
    missing_ids = [i for i in expected_range if i not in id_counts]
    out_of_range = sorted(i for i in id_counts if i not in expected_range)

    print(f"Tổng số ID có mặt: {len(id_counts)} | min={min_id}, max={max_id} | Bộ giải mã hiện tại: {len(classes)} class (0..{len(classes) - 1})")
    if missing_ids:
        missing_str = ", ".join(f"{i} ('{classes[i]}')" for i in missing_ids)
        print(f"ID không xuất hiện: {missing_str}")
    if out_of_range:
        print(f"[CẢNH BÁO] Phát hiện ID vượt ngoài bộ giải mã hiện tại: {out_of_range}")

    if "Đ" in classes:
        dd_id = classes.index("Đ")
        if dd_id in id_counts:
            sample = first_img_for_id[dd_id].name
            print(
                f"[CHÚ Ý] Có thấy ID={dd_id} ({id_counts[dd_id]} lần, ví dụ ảnh '{sample}'). "
                f"Nếu trên ảnh đó là chữ 'E' (chứ không phải 'Đ') thì nhãn gốc là 31 class -> hãy bỏ 'Đ' khỏi DEFAULT_CLASSES."
            )
        else:
            if max_id >= len(classes) - 1:
                print(
                    f"[OK] Nhãn .txt vẫn dùng bộ {len(classes)} class (0..{max_id}), chỉ là không có mẫu 'Đ' (ID={dd_id}). "
                    f"Giữ nguyên bộ giải mã {len(classes)} class để không lệch E..Z; script sẽ tự bỏ thư mục rỗng."
                )
            else:
                e_hint = ""
                if dd_id + 1 in first_img_for_id:
                    e_hint = f" (ví dụ ảnh có ID={dd_id + 1}: '{first_img_for_id[dd_id + 1].name}')"
                print(
                    f"[LƯU Ý] Không có ID={dd_id} ('Đ') và max_id={max_id} (< {len(classes) - 1}). "
                    f"Hãy mở thử 1 ảnh biển có chữ 'E'{e_hint}: nếu chữ 'E' có ID={dd_id + 1} thì giữ nguyên {len(classes)} class; "
                    f"nếu chữ 'E' có ID={dd_id} thì đổi DEFAULT_CLASSES thành bộ 31 ký tự (bỏ 'Đ')."
                )
    print("----------------------------------------------------------")


def compute_split_counts(n: int, ratios: dict[str, float]) -> tuple[int, int, int]:
    """Tính số lượng mẫu (train, val, test) sao cho tổng luôn đúng bằng n."""
    if n == 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1

    # Phân bổ theo tỷ lệ, đảm bảo ít nhất 1 mẫu cho mỗi tập khi n >= 3
    n_train = max(1, min(n - 2, round(n * ratios["train"])))
    remaining = n - n_train
    val_plus_test = ratios["val"] + ratios["test"]
    val_share = ratios["val"] / val_plus_test if val_plus_test > 0 else 0.5
    n_val = max(1, min(remaining - 1, round(remaining * val_share)))
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def assign_splits(items: list[dict], mode: str, ratios: dict[str, float], seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}

    if mode == "random":
        shuffled = items.copy()
        rng.shuffle(shuffled)
        n_tr, n_va, _ = compute_split_counts(len(shuffled), ratios)
        splits["train"] = shuffled[:n_tr]
        splits["val"] = shuffled[n_tr:n_tr + n_va]
        splits["test"] = shuffled[n_tr + n_va:]

    elif mode == "stratified":
        by_class = defaultdict(list)
        for item in items:
            by_class[item["char"]].append(item)

        for ch in sorted(by_class.keys()):
            group = by_class[ch].copy()
            rng.shuffle(group)
            n_tr, n_va, _ = compute_split_counts(len(group), ratios)
            splits["train"].extend(group[:n_tr])
            splits["val"].extend(group[n_tr:n_tr + n_va])
            splits["test"].extend(group[n_tr + n_va:])

        for s in splits:
            rng.shuffle(splits[s])

    elif mode == "by_plate":
        by_plate = defaultdict(list)
        for item in items:
            by_plate[item["source_image"]].append(item)

        plate_keys = sorted(by_plate.keys())
        rng.shuffle(plate_keys)
        n_tr, n_va, _ = compute_split_counts(len(plate_keys), ratios)

        plate_split_map = {}
        for k in plate_keys[:n_tr]:
            plate_split_map[k] = "train"
        for k in plate_keys[n_tr:n_tr + n_va]:
            plate_split_map[k] = "val"
        for k in plate_keys[n_tr + n_va:]:
            plate_split_map[k] = "test"

        for k, group in by_plate.items():
            splits[plate_split_map[k]].extend(group)

        for s in splits:
            rng.shuffle(splits[s])

    return splits


def plot_distribution(rows: list[dict], output_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] Bỏ qua vẽ biểu đồ do chưa cài matplotlib.")
        return

    chars = [r["char"] for r in rows]
    train_vals = np.array([r["train"] for r in rows])
    val_vals = np.array([r["val"] for r in rows])
    test_vals = np.array([r["test"] for r in rows])

    x = np.arange(len(chars))
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(x, train_vals, label="Train", color="#2563eb")
    ax.bar(x, val_vals, bottom=train_vals, label="Val", color="#f59e0b")
    ax.bar(x, test_vals, bottom=train_vals + val_vals, label="Test", color="#10b981")

    ax.set_title(f"Phân bố {len(chars)} ký tự theo tập Train / Val / Test (CNN Dataset)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Ký tự")
    ax.set_ylabel("Số lượng mẫu crop")
    ax.set_xticks(x)
    ax.set_xticklabels(chars, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)
    print(f"[INFO] Đã lưu biểu đồ phân bố tại: {output_path}")


# ==========================================
# 3. CHƯƠNG TRÌNH CHÍNH
# ==========================================

def create_cnn_dataset() -> None:
    validate_config()

    if not ALL_IMAGES_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {ALL_IMAGES_DIR.resolve()}")

    yolo_classes = load_classes(ALL_IMAGES_DIR, CLASSES_FILE)

    print("========== [1/4] QUÉT & KIỂM TRA NHÃN TỪ ALL_IMAGES ==========")
    pairs, missing_labels = find_image_label_pairs(ALL_IMAGES_DIR)
    print(f"Tìm thấy {len(pairs)} cặp ảnh-nhãn hợp lệ | Thiếu file nhãn: {len(missing_labels)} ảnh")

    if not pairs:
        raise RuntimeError(f"Không tìm thấy cặp ảnh + nhãn (.txt) nào trong {ALL_IMAGES_DIR}")

    if PRINT_LABEL_ID_CHECK:
        inspect_label_ids(pairs, yolo_classes)

    if CLEAN_OLD_OUTPUT and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Quét bbox trước khi gán split để không giữ toàn bộ mảng ảnh trong RAM và chỉ ghi file crop đúng 1 lần
    crop_records = []
    skipped_invalid_lines = 0
    skipped_invalid_cls = 0
    skipped_tiny_boxes = 0
    unreadable_images = 0

    for img_path, lbl_path in pairs:
        img = read_image_unicode(img_path)
        if img is None:
            unreadable_images += 1
            print(f"[SKIP] Không đọc được ảnh: {img_path}")
            continue

        h, w = img.shape[:2]
        rel_img = img_path.relative_to(ALL_IMAGES_DIR).as_posix()

        lines = lbl_path.read_text(encoding="utf-8-sig").splitlines()
        box_idx = 0
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                skipped_invalid_lines += 1
                continue

            try:
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
            except ValueError:
                skipped_invalid_lines += 1
                continue

            if not (0 <= cls_id < len(yolo_classes)):
                skipped_invalid_cls += 1
                continue

            # Chuyển tọa độ YOLO chuẩn hóa sang pixel (x1, y1, x2, y2) + padding
            x1 = int(np.floor((xc - bw / 2.0) * w)) - PADDING_PX
            y1 = int(np.floor((yc - bh / 2.0) * h)) - PADDING_PX
            x2 = int(np.ceil((xc + bw / 2.0) * w)) + PADDING_PX
            y2 = int(np.ceil((yc + bh / 2.0) * h)) + PADDING_PX

            # Giới hạn trong biên ảnh
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
                skipped_tiny_boxes += 1
                continue

            box_idx += 1
            crop_records.append({
                "char": yolo_classes[cls_id],
                "yolo_class_id": cls_id,
                "img_path": img_path,
                "source_image": rel_img,
                "plate_stem": img_path.stem,
                "box_idx": box_idx,
                "bbox": (x1, y1, x2, y2),
            })

    print(
        f"\nTổng ký tự hợp lệ cắt được: {len(crop_records)} | "
        f"Bỏ qua: {skipped_tiny_boxes} box quá nhỏ, {skipped_invalid_cls} class_id lỗi, "
        f"{skipped_invalid_lines} dòng sai định dạng, {unreadable_images} ảnh lỗi."
    )

    if not crop_records:
        raise RuntimeError("Không trích xuất được ký tự nào hợp lệ từ dữ liệu đầu vào.")

    # Lọc các class thực sự có mẫu để không tạo thư mục rỗng làm crash ImageFolder
    overall_char_counts = Counter(r["char"] for r in crop_records)
    active_classes = [ch for ch in yolo_classes if overall_char_counts[ch] > 0]
    empty_classes = [ch for ch in yolo_classes if overall_char_counts[ch] == 0]
    target_folder_classes = active_classes if DROP_EMPTY_CLASSES else yolo_classes
    cnn_class_to_id = {ch: idx for idx, ch in enumerate(target_folder_classes)}

    if empty_classes:
        action = "Bỏ qua tạo thư mục rỗng cho" if DROP_EMPTY_CLASSES else "Vẫn tạo thư mục rỗng cho"
        print(f"[INFO] {action} {len(empty_classes)} class có 0 mẫu: {empty_classes}")

    # Bước 2: Trộn & chia 8 / 1 / 1
    print(f"\n========== [2/4] TRỘN & CHIA TẬP ({SPLIT_MODE.upper()}) ==========")
    splits = assign_splits(crop_records, mode=SPLIT_MODE, ratios=SPLIT_RATIOS, seed=SEED)

    split_names = ["train", "val", "test"]
    if not DROP_EMPTY_CLASSES:
        for split in split_names:
            for ch in target_folder_classes:
                (OUTPUT_DIR / split / class_to_folder_name(ch)).mkdir(parents=True, exist_ok=True)
    else:
        for split in split_names:
            (OUTPUT_DIR / split).mkdir(parents=True, exist_ok=True)

    # Bước 3: Cắt & lưu ảnh (gom theo ảnh nguồn để mỗi ảnh biển số chỉ decode 1 lần; chỉ tạo thư mục khi có ảnh thật)
    print("\n========== [3/4] CẮT & XUẤT ẢNH RA TRAIN / VAL / TEST ==========")
    manifest_rows = []
    counts = {s: Counter() for s in split_names}
    img_cache_path = None
    img_cache_data = None

    write_queue = []
    for split in split_names:
        for idx_in_split, item in enumerate(splits[split], start=1):
            write_queue.append((split, idx_in_split, item))
    write_queue.sort(key=lambda x: str(x[2]["img_path"]))

    for split, idx_in_split, item in write_queue:
        img_path = item["img_path"]
        if img_path != img_cache_path:
            img_cache_data = read_image_unicode(img_path)
            img_cache_path = img_path

        x1, y1, x2, y2 = item["bbox"]
        crop = img_cache_data[y1:y2, x1:x2]
        if RESIZE_TO is not None:
            crop = cv2.resize(crop, RESIZE_TO, interpolation=cv2.INTER_CUBIC)

        ch = item["char"]
        folder_name = class_to_folder_name(ch)
        out_filename = f"{folder_name}_{idx_in_split:05d}_{item['plate_stem']}_b{item['box_idx']:02d}{OUTPUT_EXT.lower()}"
        dest_path = OUTPUT_DIR / split / folder_name / out_filename
        write_image_unicode(dest_path, crop, OUTPUT_EXT.lower())

        counts[split][ch] += 1
        manifest_rows.append({
            "split": split,
            "char": ch,
            "cnn_class_id": cnn_class_to_id[ch],
            "yolo_class_id": item["yolo_class_id"],
            "folder": folder_name,
            "crop_rel_path": dest_path.relative_to(OUTPUT_DIR).as_posix(),
            "source_image": item["source_image"],
            "bbox_x1y1x2y2": f"{x1},{y1},{x2},{y2}",
            "crop_w": x2 - x1 if RESIZE_TO is None else RESIZE_TO[0],
            "crop_h": y2 - y1 if RESIZE_TO is None else RESIZE_TO[1],
        })

    split_order = {"train": 0, "val": 1, "test": 2}
    manifest_rows.sort(key=lambda r: (split_order[r["split"]], r["cnn_class_id"], r["crop_rel_path"]))

    # Lưu classes.txt và class_mapping.json khớp đúng các thư mục CNN thực tế
    (OUTPUT_DIR / "classes.txt").write_text("\n".join(target_folder_classes) + "\n", encoding="utf-8")
    folder_to_char = {class_to_folder_name(ch): ch for ch in target_folder_classes}
    meta = {
        "split_mode": SPLIT_MODE,
        "split_ratios": SPLIT_RATIOS,
        "seed": SEED,
        "padding_px": PADDING_PX,
        "resize_to": RESIZE_TO,
        "drop_empty_classes": DROP_EMPTY_CLASSES,
        "num_classes": len(target_folder_classes),
        "classes": target_folder_classes,
        "empty_classes": empty_classes,
        "yolo_classes_decoder": yolo_classes,
        "class_to_id": cnn_class_to_id,
        "folder_to_char": folder_to_char,
        "imagefolder_sorted_folders": sorted(folder_to_char.keys()),
    }
    (OUTPUT_DIR / "class_mapping.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    manifest_csv = OUTPUT_DIR / "crops_manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split", "char", "cnn_class_id", "yolo_class_id", "folder", "crop_rel_path",
                "source_image", "bbox_x1y1x2y2", "crop_w", "crop_h",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Bước 4: In và xuất phân bố ký tự trong từng tập
    print("\n========== [4/4] PHÂN BỐ KÝ TỰ TRONG MỖI TẬP ==========")
    report_classes = yolo_classes if KEEP_EMPTY_IN_REPORT else active_classes
    total_counts = Counter()
    for s in split_names:
        total_counts.update(counts[s])

    grand_total = sum(total_counts.values())
    split_totals = {s: sum(counts[s].values()) for s in split_names}

    header = (
        f"{'Char':<5}{'Train':>8}{'Train%':>8}"
        f"{'Val':>7}{'Val%':>7}"
        f"{'Test':>7}{'Test%':>7}"
        f"{'Total':>8}{'All%':>8}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    dist_rows = []
    partial_missing = []

    for ch in report_classes:
        tr = counts["train"][ch]
        va = counts["val"][ch]
        te = counts["test"][ch]
        tot = total_counts[ch]

        tr_pct = (tr / tot * 100) if tot > 0 else 0.0
        va_pct = (va / tot * 100) if tot > 0 else 0.0
        te_pct = (te / tot * 100) if tot > 0 else 0.0
        all_pct = (tot / grand_total * 100) if grand_total > 0 else 0.0

        print(
            f"{ch:<5}{tr:>8}{tr_pct:>7.1f}%"
            f"{va:>7}{va_pct:>6.1f}%"
            f"{te:>7}{te_pct:>6.1f}%"
            f"{tot:>8}{all_pct:>7.2f}%"
        )

        zeros = [s for s in split_names if counts[s][ch] == 0]
        if tot > 0 and zeros:
            partial_missing.append((ch, zeros))

        dist_rows.append({
            "char": ch,
            "cnn_class_id": cnn_class_to_id.get(ch, ""),
            "yolo_class_id": yolo_classes.index(ch),
            "active_in_cnn": ch in target_folder_classes,
            "folder": class_to_folder_name(ch) if ch in target_folder_classes else "",
            "train": tr,
            "train_pct_of_char": round(tr_pct, 2),
            "val": va,
            "val_pct_of_char": round(va_pct, 2),
            "test": te,
            "test_pct_of_char": round(te_pct, 2),
            "total": tot,
            "pct_of_dataset": round(all_pct, 4),
        })

    print(sep)
    print(
        f"{'TOTAL':<5}{split_totals['train']:>8}"
        f"{(split_totals['train'] / grand_total * 100):>7.1f}%"
        f"{split_totals['val']:>7}"
        f"{(split_totals['val'] / grand_total * 100):>6.1f}%"
        f"{split_totals['test']:>7}"
        f"{(split_totals['test'] / grand_total * 100):>6.1f}%"
        f"{grand_total:>8}{100.0:>7.2f}%"
    )

    dist_csv = OUTPUT_DIR / "char_distribution.csv"
    with open(dist_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "char", "cnn_class_id", "yolo_class_id", "active_in_cnn", "folder",
                "train", "train_pct_of_char",
                "val", "val_pct_of_char",
                "test", "test_pct_of_char",
                "total", "pct_of_dataset",
            ],
        )
        writer.writeheader()
        writer.writerows(dist_rows)

    if SAVE_BAR_CHART:
        plot_distribution(dist_rows, OUTPUT_DIR / "char_distribution.png")

    if empty_classes:
        print(f"\n[GHI CHÚ] Class có 0 mẫu toàn bộ dataset (đã loại khỏi thư mục CNN): {empty_classes}")

    if partial_missing:
        print("\n[CẢNH BÁO] Class CÓ mẫu nhưng bị thiếu (0 ảnh) ở một số tập con (cần lưu ý khi dùng ImageFolder):")
        for ch, zeros in partial_missing:
            print(f"  - '{ch}': thiếu ở {', '.join(zeros)}")

    # Kiểm tra chéo: tổng file ảnh khớp bảng phân bố & không có thư mục rỗng nếu DROP_EMPTY_CLASSES=True
    for split in split_names:
        actual_files = sum(1 for p in (OUTPUT_DIR / split).rglob(f"*{OUTPUT_EXT.lower()}") if p.is_file())
        assert actual_files == split_totals[split], f"Lệch số ảnh ở tập {split}: thực tế {actual_files} != đếm {split_totals[split]}"
        if DROP_EMPTY_CLASSES:
            empty_dirs = [d.name for d in (OUTPUT_DIR / split).iterdir() if d.is_dir() and not any(d.iterdir())]
            assert not empty_dirs, f"Phát hiện thư mục rỗng trong {split}: {empty_dirs}"

    print("\n========== HOÀN TẤT ==========")
    print(f"Số class CNN    : {len(target_folder_classes)} class (từ bộ giải mã {len(yolo_classes)} class)")
    print("CNN dataset dir :", OUTPUT_DIR.resolve())
    print("Phân bố CSV     :", dist_csv)
    print("Manifest CSV    :", manifest_csv)
    print("Class mapping   :", OUTPUT_DIR / "class_mapping.json")


if __name__ == "__main__":
    create_cnn_dataset()
