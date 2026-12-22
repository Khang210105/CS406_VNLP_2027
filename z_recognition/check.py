from pathlib import Path
from collections import Counter, defaultdict

# Đường dẫn thư mục labels
label_root = Path("./z_recognition/model_parseq/dataset/stratified/labels")

# Lưu biển số và các file chứa biển số đó
plate_files = defaultdict(list)

# Duyệt qua train, val, test
for split in ["train", "val", "test"]:
    split_dir = label_root / split

    for file in split_dir.glob("*.txt"):
        plate = file.read_text(encoding="utf-8").strip()

        if plate:
            plate_files[plate].append({
                "split": split,
                "file": file.name
            })

# Tìm biển số xuất hiện nhiều hơn 1 lần
duplicates = {
    plate: locations
    for plate, locations in plate_files.items()
    if len(locations) > 1
}

# Thống kê
total_files = sum(len(files) for files in plate_files.values())
unique_plates = len(plate_files)

print(f"Tổng số biển số: {total_files}")
print(f"Số biển số duy nhất: {unique_plates}")
print(f"Số biển số bị trùng: {len(duplicates)}")

if duplicates:
    print("\nCác biển số bị trùng:")
    for plate, locations in duplicates.items():
        print(f"\n{plate}: xuất hiện {len(locations)} lần")
        for loc in locations:
            print(f"  - {loc['split']}/{loc['file']}")
else:
    print("\nKhông có biển số nào bị trùng!")
