import numpy as np

def format_plate_simple(raw_text: str) -> str:
    """Format đơn giản dạng 50AD-12345 (bạn có thể tùy chỉnh thêm sau)."""
    clean = "".join(ch for ch in raw_text.upper() if ch.isalnum())
    if len(clean) >= 8:
        # Biển xe máy/ô tô 8-9 ký tự: tách 4 ký tự đầu + dấu gạch ngang
        return f"{clean[:4]}-{clean[4:]}"
    return clean

def predict_yolo_ocr(crop_img, yolo_char_model, conf=0.25) -> str:
    """
    Chạy YOLO detect từng ký tự trên ảnh biển số đã crop
    và ghép các ký tự thành 1 chuỗi hoàn chỉnh (hỗ trợ cả biển 1 dòng và 2 dòng).
    """
    results = yolo_char_model(crop_img, conf=conf, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return ""

    boxes = results[0].boxes
    names = results[0].names

    chars = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cls_id = int(box.cls[0].item())
        score = float(box.conf[0].item())
        label = str(names[cls_id])

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        h = y2 - y1
        chars.append({"label": label, "cx": cx, "cy": cy, "h": h, "conf": score})

    if not chars:
        return ""

    # Kiểm tra biển 1 dòng hay 2 dòng dựa trên độ lệch trục Y so với chiều cao trung bình của ký tự
    avg_h = np.mean([c["h"] for c in chars])
    ys = [c["cy"] for c in chars]

    if (max(ys) - min(ys)) > avg_h * 0.6:
        # Biển 2 dòng: chia dòng trên / dòng dưới theo ngưỡng giữa trục Y
        y_mid = (max(ys) + min(ys)) / 2.0
        line1 = sorted([c for c in chars if c["cy"] < y_mid], key=lambda c: c["cx"])
        line2 = sorted([c for c in chars if c["cy"] >= y_mid], key=lambda c: c["cx"])
        raw_text = "".join(c["label"] for c in line1) + "".join(c["label"] for c in line2)
    else:
        # Biển 1 dòng: sắp xếp từ trái sang phải
        line = sorted(chars, key=lambda c: c["cx"])
        raw_text = "".join(c["label"] for c in line)

    return format_plate_simple(raw_text)