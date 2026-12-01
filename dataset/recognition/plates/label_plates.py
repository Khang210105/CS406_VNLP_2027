import cv2
import torch
import numpy as np

import sys
from pathlib import Path
from PIL import Image
from torchvision import transforms

from strhub.models.parseq.system import PARSeq

# =====================================================
# PROJECT ROOT
# =====================================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from recognition.preprocess import preprocess_plate

# =====================================================
# CONFIG
# =====================================================

DATASET_DIR = ROOT / "dataset" / "processed"

MODEL_PATH = ROOT / "recognition" / "model_2" / "parseq_model.ckpt"

VIEWS = ["view1"]

IMG_W = 320
IMG_H = 128

CHARS = "0123456789ABCDEFGHKLMNPRSTUVXYZĐ"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================================
# TRANSFORM
# Giống preprocessing khi huấn luyện PARSeq
# =====================================================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_H, IMG_W)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# =====================================================
# LOAD MODEL
# =====================================================

model = PARSeq.load_from_checkpoint(
    MODEL_PATH,
    map_location=DEVICE
)

model = model.to(DEVICE).eval()



print("Đã load mô hình PARSeq!")


# =====================================================
# OCR PREDICTION
# =====================================================

def predict_plate(image_path):
    image_data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    # Tiền xử lý giống lúc huấn luyện
    processed_gray = preprocess_plate(image)

    if len(processed_gray.shape) == 2:
        processed_rgb = cv2.cvtColor(
            processed_gray,
            cv2.COLOR_GRAY2RGB
        )
    else:
        processed_rgb = cv2.cvtColor(
            processed_gray,
            cv2.COLOR_BGR2RGB
        )

    image_tensor = transform(processed_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        preds = model(image_tensor)

        decode_output = model.tokenizer.decode(preds)

        decoded_strings = (
            decode_output[0]
            if isinstance(decode_output, tuple)
            else decode_output
        )

    prediction = str(decoded_strings[0])
    prediction = prediction.split("[E]")[0].strip()

    return prediction


# =====================================================
# PROCESS DATASET
# =====================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process_view(view_name):
    view_dir = ROOT / "dataset" / "processed" / view_name
    print(view_dir)
    if not view_dir.exists():
        print(f"Không tìm thấy {view_dir}")
        return

    folders = [p for p in view_dir.iterdir() if p.is_dir()]

    print(f"\n===== {view_name}: {len(folders)} ảnh =====")

    for folder in folders:
        image_paths = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]

        if not image_paths:
            print(f"Bỏ qua: {folder.name} (không có ảnh)")
            continue

        image_path = image_paths[0]
        label_path = folder / "label.txt"

        try:
            prediction = predict_plate(image_path)

            label_path.write_text(
                prediction,
                encoding="utf-8"
            )

            print(f"{folder.name}: {prediction}")

        except Exception as e:
            print(f"Lỗi {folder.name}: {e}")


# =====================================================
# MAIN
# =====================================================

for view in VIEWS:
    process_view(view)

print("\nHoàn tất OCR toàn bộ dataset!")

# python ./dataset/processed/label_plates.py