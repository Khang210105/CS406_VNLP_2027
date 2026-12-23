import os
import base64
import string
import threading
import traceback
from pathlib import Path
from flask import Flask, render_template, request, jsonify, Response

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from yolo_ocr import predict_yolo_ocr, format_plate_simple

# Đặt template_folder='.' để Flask đọc trực tiếp file HTML cùng thư mục ./demo/
app = Flask(__name__, template_folder='.')

# =====================================================================
# CẤU HÌNH ĐƯỜNG DẪN MÔ HÌNH (Tương đối từ thư mục ./demo/)
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent.parent

YOLO_DETECT_PATH = BASE_DIR / "z_detection" / "plate-detection.pt"
YOLO_OCR_PATH    = BASE_DIR / "z_recognition" / "model_yolo26s" / "yolo26s_ocr.pt"
PARSEQ_CKPT_PATH = BASE_DIR / "z_recognition" / "model_parseq" / "parseq.pt"

print("PARSeq checkpoint:", PARSEQ_CKPT_PATH.resolve())
print("PARSeq exists:", PARSEQ_CKPT_PATH.is_file())

CHARSET_94 = string.digits + string.ascii_lowercase + string.ascii_uppercase + string.punctuation

PARSEQ_CONFIG = {
    "img_size": [224, 224],     # 14 x 14 = 196 patches với patch_size=[16, 16]
    "charset": CHARSET_94,      # 94 ký tự (head.weight = 95, text_embed = 97)
    "enc_num_heads": 6,         # Mặc định PARSeq (ViT-Small); nếu đọc ra chữ loạn thì thử đổi thành 12
    "dec_num_heads": 12,
}

# Giá trị khởi tạo mặc định (được điều khiển trực tiếp từ thanh trượt trên giao diện)
DEFAULT_CONF_DETECT = 0.25
DEFAULT_CONF_CHAR   = 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CURRENT_CONF_DETECT = DEFAULT_CONF_DETECT
CURRENT_CONF_CHAR   = DEFAULT_CONF_CHAR
CONF_CHAR_VERSION   = 0

LAST_IMAGE = None
CURRENT_VIDEO_PATH = None
CURRENT_VIDEO_SESSION = 0
VIDEO_ACTIVE = False
LATEST_VIDEO_RESULTS = []

STATE_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()


def clamp_conf(value, default=0.25) -> float:
    """Ép kiểu và giới hạn confidence trong [0.01, 0.99] để tránh conf=0 làm tràn box."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.01, min(0.99, round(v, 2)))


# =====================================================================
# NẠP 3 MÔ HÌNH
# =====================================================================
print(f"🔄 Loading YOLO Plate Detector: {YOLO_DETECT_PATH}")
yolo_detector = YOLO(str(YOLO_DETECT_PATH))

print(f"🔄 Loading YOLO Character OCR: {YOLO_OCR_PATH}")
yolo_ocr_model = YOLO(str(YOLO_OCR_PATH))

print(f"🔄 Loading PARSeq OCR: {PARSEQ_CKPT_PATH}")
parseq_model = None
parseq_transform = None

def load_parseq(model_path: Path):
    """Nạp PARSeq từ file .pt chỉ chứa state_dict (OrderedDict)."""
    if not model_path.exists():
        print(f"⚠️ Không tìm thấy file PARSeq tại: {model_path}. Chế độ PARSeq sẽ tạm tắt.")
        return None, None

    try:
        from strhub.models.parseq.system import PARSeq

        # Nạp lên CPU trước vì PARSeq(...) khởi tạo trên CPU, tránh tốn VRAM/copy thừa
        try:
            sd = torch.load(str(model_path), map_location="cpu", weights_only=False)
        except TypeError:
            sd = torch.load(str(model_path), map_location="cpu")

        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]

        # Tự suy ra kiến trúc từ shape của state_dict
        embed_dim, _, patch_h, patch_w = sd["encoder.patch_embed.proj.weight"].shape
        num_patches = sd["encoder.pos_embed"].shape[1]
        max_label_length = sd["pos_queries"].shape[1] - 1
        enc_depth = len({k.split(".")[2] for k in sd if k.startswith("encoder.blocks.")})
        dec_depth = len({k.split(".")[2] for k in sd if k.startswith("decoder.layers.")})

        enc_hidden = sd["encoder.blocks.0.mlp.fc1.weight"].shape[0]
        dec_hidden = sd["decoder.layers.0.linear1.weight"].shape[0]
        if enc_hidden % embed_dim != 0 or dec_hidden % embed_dim != 0:
            print(
                f"❌ mlp_ratio không nguyên! embed_dim={embed_dim}, "
                f"enc_hidden={enc_hidden}, dec_hidden={dec_hidden}."
            )
            return None, None
        enc_mlp_ratio = enc_hidden // embed_dim
        dec_mlp_ratio = dec_hidden // embed_dim

        expected_charset_len = sd["head.weight"].shape[0] - 1
        expected_embed_rows = sd["text_embed.embedding.weight"].shape[0]

        img_h, img_w = PARSEQ_CONFIG["img_size"]
        charset = PARSEQ_CONFIG["charset"]
        enc_num_heads = PARSEQ_CONFIG["enc_num_heads"]
        dec_num_heads = PARSEQ_CONFIG["dec_num_heads"]

        if embed_dim % enc_num_heads != 0 or embed_dim % dec_num_heads != 0:
            print(
                f"❌ Sai num_heads! embed_dim={embed_dim} phải chia hết cho "
                f"enc_num_heads={enc_num_heads} và dec_num_heads={dec_num_heads}."
            )
            return None, None

        actual_patches = (img_h // patch_h) * (img_w // patch_w)
        if img_h % patch_h != 0 or img_w % patch_w != 0 or actual_patches != num_patches:
            print(
                f"❌ Sai img_size! patch_size={[patch_h, patch_w]}, "
                f"pos_embed cần {num_patches} patches nhưng img_size={[img_h, img_w]} "
                f"tạo ra {actual_patches} patches (hoặc không chia hết cho patch_size)."
            )
            return None, None

        if len(charset) != expected_charset_len or expected_embed_rows != expected_charset_len + 3:
            print(
                f"❌ Sai charset/token! File {model_path.name} có head={expected_charset_len + 1}, "
                f"text_embed={expected_embed_rows} (cần charset đúng {expected_charset_len} ký tự), "
                f"nhưng PARSEQ_CONFIG['charset'] hiện có {len(charset)} ký tự."
            )
            return None, None

        model = PARSeq(
            charset_train=charset,
            charset_test=charset,
            max_label_length=max_label_length,
            batch_size=1,
            lr=1e-4,
            warmup_pct=0.075,
            weight_decay=0.0,
            img_size=[img_h, img_w],
            patch_size=[patch_h, patch_w],
            embed_dim=embed_dim,
            enc_num_heads=enc_num_heads,
            enc_mlp_ratio=enc_mlp_ratio,
            enc_depth=enc_depth,
            dec_num_heads=dec_num_heads,
            dec_mlp_ratio=dec_mlp_ratio,
            dec_depth=dec_depth,
            perm_num=6,
            perm_forward=True,
            perm_mirrored=True,
            decode_ar=True,
            refine_iters=1,
            dropout=0.1,
        )

        # Checkpoint không có tiền tố "model.", nhưng PARSeq hiện tại yêu cầu tiền tố này
        sd = {
            f"model.{key}": value
            for key, value in sd.items()
        }

        model.load_state_dict(sd, strict=True)
        model = model.eval().to(DEVICE)

        img_transform = transforms.Compose([
            transforms.Resize((img_h, img_w), transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(0.5, 0.5),
        ])
        print(
            f"✅ Loaded PARSeq ({img_h}x{img_w}, patch={[patch_h, patch_w]}, "
            f"dim={embed_dim}, depth={enc_depth}/{dec_depth}, "
            f"heads={enc_num_heads}/{dec_num_heads}, "
            f"max_len={max_label_length}, charset={len(charset)} chars) from {model_path.name}"
        )
        return model, img_transform

    except Exception as e:
        print("=" * 60)
        print("❌ PARSEQ LOADING FAILED")
        print(f"File: {model_path.resolve()}")
        print(f"Error: {type(e).__name__}: {e}")
        traceback.print_exc()
        print("=" * 60)

        return None, None

parseq_model, parseq_transform = load_parseq(PARSEQ_CKPT_PATH)

# =====================================================================
# HÀM DỰ ĐOÁN OCR
# =====================================================================
def single_ocr_predict(crop_img, model_type="yolo_ocr", conf_char=DEFAULT_CONF_CHAR) -> dict:
    if crop_img is None or crop_img.size == 0:
        return {"text": "", "province": "N/A"}

    if model_type == "parseq":
        if parseq_model is None:
            return {"text": "PARSeq chưa được nạp", "province": "N/A"}

        rgb_img = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        x = parseq_transform(pil_img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = parseq_model(x)
            probs = logits.softmax(-1)
            preds, _ = parseq_model.tokenizer.decode(probs)
            raw_text = preds[0].strip()

        formatted = format_plate_simple(raw_text)
    else:
        # Dùng YOLO Character OCR với ngưỡng từ thanh trượt
        formatted = predict_yolo_ocr(crop_img, yolo_ocr_model, conf=conf_char)

    return {"text": formatted, "province": "Việt Nam"}

# =====================================================================
# PIPELINE ẢNH TĨNH (CHẠY SONG SONG CẢ YOLO26s VÀ PARSeq)
# =====================================================================
def process_image_pipeline(image, conf_detect=DEFAULT_CONF_DETECT, conf_char=DEFAULT_CONF_CHAR):
    with INFERENCE_LOCK:
        results = yolo_detector(image, conf=conf_detect, verbose=False)
        plates_found = []

        if not results or results[0].boxes is None:
            return plates_found

        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        h, w = image.shape[:2]
        for box in boxes:
            x1, y1, x2, y2 = box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            cropped = image[y1:y2, x1:x2]
            if cropped.size == 0:
                continue

            _, buf_crop = cv2.imencode('.jpg', cropped)
            cropped_b64 = base64.b64encode(buf_crop.tobytes()).decode('utf-8')

            yolo_res = single_ocr_predict(cropped, "yolo_ocr", conf_char=conf_char)
            parseq_res = single_ocr_predict(cropped, "parseq")

            plates_found.append({
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "yolo_text": yolo_res["text"],
                "parseq_text": parseq_res["text"],
                "province": yolo_res["province"],
                "cropped_img": cropped_b64,
            })
        return plates_found

def generate_result_image(image, plates):
    """Vẽ bounding box bằng OpenCV (nhanh và thread-safe khi kéo thanh trượt)."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 250)))

    for p in plates:
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (102, 255, 0), thickness)

    ok, buf = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Không thể nén ảnh kết quả.")
    return base64.b64encode(buf.tobytes()).decode('utf-8')

# =====================================================================
# STREAMING VIDEO (ĐỌC NGƯỠNG ĐỘNG THEO TỪNG FRAME)
# =====================================================================
def generate_video_stream():
    global CURRENT_VIDEO_PATH, CURRENT_VIDEO_SESSION, VIDEO_ACTIVE, LATEST_VIDEO_RESULTS
    with STATE_LOCK:
        video_path = CURRENT_VIDEO_PATH
        session_id = CURRENT_VIDEO_SESSION

    if not video_path or not os.path.exists(video_path):
        with STATE_LOCK:
            VIDEO_ACTIVE = False
        return

    cap = cv2.VideoCapture(video_path)
    track_history = {}

    try:
        while cap.isOpened():
            with STATE_LOCK:
                if session_id != CURRENT_VIDEO_SESSION:
                    break
                conf_detect = CURRENT_CONF_DETECT
                conf_char = CURRENT_CONF_CHAR
                char_ver = CONF_CHAR_VERSION

            ret, frame = cap.read()
            if not ret:
                break

            with INFERENCE_LOCK:
                results = yolo_detector.track(
                    frame, persist=True, conf=conf_detect, verbose=False, tracker="bytetrack.yaml"
                )

                updated = False
                if results and results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                    track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                    h, w = frame.shape[:2]

                    for box, track_id in zip(boxes, track_ids):
                        tid = int(track_id)
                        x1, y1, x2, y2 = box
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        cropped = frame[y1:y2, x1:x2]
                        if cropped.size == 0:
                            continue

                        if tid not in track_history:
                            track_history[tid] = {
                                "id": tid,
                                "yolo_text": "",
                                "yolo_done": False,
                                "yolo_ver": -1,
                                "parseq_text": "",
                                "parseq_done": False,
                                "cropped_img": "",
                            }

                        entry = track_history[tid]
                        need_crop = not entry["cropped_img"]

                        # Nếu người dùng vừa kéo thanh trượt YOLO OCR, cho phép đọc lại
                        if not entry["yolo_done"] or entry["yolo_ver"] != char_ver:
                            yolo_text = single_ocr_predict(cropped, "yolo_ocr", conf_char=conf_char)["text"]
                            entry["yolo_text"] = yolo_text
                            entry["yolo_ver"] = char_ver
                            entry["yolo_done"] = len(yolo_text) >= 4
                            if entry["yolo_done"]:
                                need_crop = True
                            updated = True

                        if not entry["parseq_done"]:
                            if parseq_model is None:
                                entry["parseq_text"] = "PARSeq chưa được nạp"
                                entry["parseq_done"] = True
                            else:
                                parseq_text = single_ocr_predict(cropped, "parseq")["text"]
                                entry["parseq_text"] = parseq_text
                                if len(parseq_text) >= 4:
                                    entry["parseq_done"] = True
                                    need_crop = True
                            updated = True

                        if need_crop:
                            _, buf_crop = cv2.imencode('.jpg', cropped)
                            entry["cropped_img"] = base64.b64encode(buf_crop.tobytes()).decode('utf-8')
                            updated = True

                        # Chỉ vẽ bounding box, bỏ nhãn biển số trên khung nhận diện
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (102, 255, 0), 2)

            if updated:
                snapshot = [
                    {
                        "id": v["id"],
                        "yolo_text": v["yolo_text"],
                        "parseq_text": v["parseq_text"],
                        "cropped_img": v["cropped_img"],
                    }
                    for _, v in sorted(track_history.items())
                ]
                with STATE_LOCK:
                    if session_id == CURRENT_VIDEO_SESSION:
                        LATEST_VIDEO_RESULTS = snapshot

            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    finally:
        cap.release()
        with STATE_LOCK:
            if session_id == CURRENT_VIDEO_SESSION:
                VIDEO_ACTIVE = False

# =====================================================================
# ROUTES
# =====================================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global LAST_IMAGE, CURRENT_VIDEO_PATH, CURRENT_VIDEO_SESSION
    global VIDEO_ACTIVE, LATEST_VIDEO_RESULTS
    global CURRENT_CONF_DETECT, CURRENT_CONF_CHAR, CONF_CHAR_VERSION

    if 'image' not in request.files:
        return jsonify({"error": "Không tìm thấy file ảnh hoặc video"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "File trống"}), 400

    conf_detect = clamp_conf(request.form.get("conf_detect"), DEFAULT_CONF_DETECT)
    conf_char = clamp_conf(request.form.get("conf_char"), DEFAULT_CONF_CHAR)

    with STATE_LOCK:
        CURRENT_CONF_DETECT = conf_detect
        if conf_char != CURRENT_CONF_CHAR:
            CONF_CHAR_VERSION += 1
        CURRENT_CONF_CHAR = conf_char

    filename = file.filename.lower()

    if filename.endswith(('.mp4', '.mov', '.avi', '.mkv')):
        temp_path = str(Path(__file__).resolve().parent / "temp_input.mp4")
        file.save(temp_path)
        with STATE_LOCK:
            LAST_IMAGE = None
            CURRENT_VIDEO_SESSION += 1
            CURRENT_VIDEO_PATH = temp_path
            LATEST_VIDEO_RESULTS = []
            VIDEO_ACTIVE = True
        return jsonify({"is_video": True})

    try:
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({"error": "Định dạng file không hợp lệ"}), 400

        with STATE_LOCK:
            LAST_IMAGE = image.copy()
            CURRENT_VIDEO_SESSION += 1  # Dừng video cũ nếu còn chạy
            VIDEO_ACTIVE = False

        plates = process_image_pipeline(image, conf_detect=conf_detect, conf_char=conf_char)
        result_image_b64 = generate_result_image(image, plates)

        return jsonify({
            "is_video": False,
            "success": True,
            "plates": plates,
            "image": result_image_b64,
            "conf_detect": conf_detect,
            "conf_char": conf_char,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/repredict', methods=['POST'])
def repredict():
    """Chạy lại nhận diện & OCR trên ảnh đang xem khi kéo thanh trượt."""
    global CURRENT_CONF_DETECT, CURRENT_CONF_CHAR, CONF_CHAR_VERSION
    payload = request.get_json(silent=True) or {}
    conf_detect = clamp_conf(payload.get("conf_detect"), DEFAULT_CONF_DETECT)
    conf_char = clamp_conf(payload.get("conf_char"), DEFAULT_CONF_CHAR)

    with STATE_LOCK:
        CURRENT_CONF_DETECT = conf_detect
        if conf_char != CURRENT_CONF_CHAR:
            CONF_CHAR_VERSION += 1
        CURRENT_CONF_CHAR = conf_char
        image = None if LAST_IMAGE is None else LAST_IMAGE.copy()

    if image is None:
        return jsonify({"error": "Chưa có ảnh để chạy lại"}), 400

    try:
        plates = process_image_pipeline(image, conf_detect=conf_detect, conf_char=conf_char)
        result_image_b64 = generate_result_image(image, plates)
        return jsonify({
            "success": True,
            "plates": plates,
            "image": result_image_b64,
            "conf_detect": conf_detect,
            "conf_char": conf_char,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/update_conf', methods=['POST'])
def update_conf():
    """Cập nhật ngưỡng confidence trực tiếp khi video đang phát."""
    global CURRENT_CONF_DETECT, CURRENT_CONF_CHAR, CONF_CHAR_VERSION
    payload = request.get_json(silent=True) or {}
    conf_detect = clamp_conf(payload.get("conf_detect"), DEFAULT_CONF_DETECT)
    conf_char = clamp_conf(payload.get("conf_char"), DEFAULT_CONF_CHAR)

    with STATE_LOCK:
        CURRENT_CONF_DETECT = conf_detect
        if conf_char != CURRENT_CONF_CHAR:
            CONF_CHAR_VERSION += 1
        CURRENT_CONF_CHAR = conf_char

    return jsonify({
        "success": True,
        "conf_detect": conf_detect,
        "conf_char": conf_char,
    })

@app.route('/video_results')
def video_results():
    with STATE_LOCK:
        return jsonify({
            "active": VIDEO_ACTIVE,
            "plates": LATEST_VIDEO_RESULTS
        })

@app.route('/video_feed')
def video_feed():
    return Response(generate_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Tắt reloader khi debug để tránh nạp lại 3 model 2 lần gây tốn RAM/VRAM
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)