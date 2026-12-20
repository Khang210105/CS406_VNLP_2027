from pathlib import Path

# Trỏ tới thư mục chứa nhãn bạn vừa sửa xong (hoặc trỏ cả folder ./auto_labeled)
TARGET_DIR = Path("./recognition/dataset/kaggle/labels/test")


def sort_plate_boxes(items):
    if not items:
        return []

    avg_h = sum(item[4] for item in items) / len(items)
    line_thresh = avg_h * 0.5

    # Sắp xếp sơ bộ từ trên xuống dưới theo tọa độ y
    items_by_y = sorted(items, key=lambda x: x[2])

    # Gom các ký tự cùng dòng
    rows = []
    for item in items_by_y:
        if not rows:
            rows.append([item])
        else:
            row_mean_y = sum(x[2] for x in rows[-1]) / len(rows[-1])
            if abs(item[2] - row_mean_y) < line_thresh:
                rows[-1].append(item)
            else:
                rows.append([item])

    # Sắp xếp từng dòng từ trái qua phải theo tọa độ x
    sorted_items = []
    for row in rows:
        row.sort(key=lambda x: x[1])
        sorted_items.extend(row)

    return sorted_items


count = 0
abnormal_files = []

for txt_path in sorted(TARGET_DIR.rglob("*.txt")):
    if txt_path.stem == "classes":
        continue

    lines = [
        l.strip()
        for l in txt_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if not lines:
        abnormal_files.append((txt_path.name, 0))
        continue

    raw_items = []
    for line in lines:
        parts = line.split()
        if len(parts) == 5:
            raw_items.append(
                (
                    int(parts[0]),
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )
            )

    sorted_items = sort_plate_boxes(raw_items)
    new_lines = [
        f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
        for c, xc, yc, w, h in sorted_items
    ]
    txt_path.write_text("\n".join(new_lines), encoding="utf-8")
    count += 1

    # Kiểm tra luôn xem sau khi sửa tay có file nào lỡ bị thiếu hoặc thừa box không
    if len(sorted_items) not in (8, 9):
        abnormal_files.append((txt_path.name, len(sorted_items)))

print(f"Đã sắp xếp lại thứ tự chuẩn cho {count} file nhãn.")
if abnormal_files:
    print(f"\nCảnh báo: Còn {len(abnormal_files)} file có số ký tự khác 8 hoặc 9:")
    for name, n in abnormal_files:
        print(f"  - {name}: {n} box")
else:
    print("Toàn bộ file nhãn đều đã đủ 8 hoặc 9 ký tự!")