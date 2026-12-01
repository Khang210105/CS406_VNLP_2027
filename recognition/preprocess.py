"""Preprocessing ảnh biển số cho PARSeq.

Pipeline:
1) Perspective correction (nếu tìm được tứ giác biển số đáng tin cậy)
2) Grayscale + deskew
3) Resize về 320x128
4) Denoise nhẹ
5) CLAHE nhẹ + unsharp masking

Lưu ý: các bước hình học được thực hiện trước resize để tránh làm méo/suy giảm
chi tiết nhiều lần. Không dùng super-resolution sinh ảnh vì có thể tạo ký tự giả.
"""

import cv2
import numpy as np

IMG_W = 320
IMG_H = 128


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm theo thứ tự TL, TR, BR, BL."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image: np.ndarray) -> np.ndarray:
    """Nắn phối cảnh khi phát hiện được tứ giác lớn, hợp lệ.

    Nếu không tìm được tứ giác đủ tin cậy thì giữ nguyên ảnh crop.
    Kích thước ảnh sau warp được tính theo cạnh tứ giác, chưa ép về 320x128.
    """
    gray = to_gray(image)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return image

    image_area = image.shape[0] * image.shape[1]
    # Xét các contour lớn nhất trước; tránh chọn các chi tiết nhỏ bên trong biển số.
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if area < 0.20 * image_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        rect = _order_points(approx.reshape(4, 2).astype(np.float32))
        tl, tr, br, bl = rect
        width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
        height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
        if width < 2 or height < 2:
            continue

        # Tránh warp một contour gần vuông/không giống vùng biển số ngang.
        if width / float(height) < 1.2:
            continue

        dst = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(
            image, matrix, (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    return image


def deskew(gray: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Ước lượng độ nghiêng bằng Hough; chỉ xoay khi có đủ đường ngang tin cậy."""
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 1800,  # bước góc 0.1 độ
        threshold=max(20, int(w * 0.15)),
        minLineLength=max(10, int(w * 0.25)),
        maxLineGap=max(5, int(w * 0.03)),
    )

    if lines is None:
        return gray

    angles = []
    weights = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 1:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) <= max_angle:
            angles.append(angle)
            weights.append(np.hypot(dx, dy))

    # Không tự xoay nếu chỉ phát hiện được quá ít đường, tránh xoay sai do nét ký tự.
    if len(angles) < 2:
        return gray

    angle = float(np.average(angles, weights=weights))
    if abs(angle) < 0.5 or abs(angle) > max_angle:
        return gray

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def resize_plate(gray: np.ndarray) -> np.ndarray:
    """Resize về đúng kích thước; chọn nội suy theo hướng resize."""
    h, w = gray.shape[:2]
    if w > IMG_W or h > IMG_H:
        interpolation = cv2.INTER_AREA  # downsampling: giảm aliasing
    else:
        interpolation = cv2.INTER_CUBIC  # upsampling: ít ringing hơn Lanczos
    return cv2.resize(gray, (IMG_W, IMG_H), interpolation=interpolation)


def denoise(gray: np.ndarray) -> np.ndarray:
    """Khử nhiễu nhẹ, ưu tiên giữ biên nét chữ."""
    return cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)


def sharpen(gray: np.ndarray) -> np.ndarray:
    """Unsharp masking mức nhẹ; hạn chế tạo viền giả quanh ký tự."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(gray, 1.25, blurred, -0.25, 0)


def enhance_image(gray: np.ndarray) -> np.ndarray:
    """Tăng tương phản cục bộ nhẹ rồi sharpen sau khi khử nhiễu."""
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return sharpen(gray)


def preprocess_plate(image: np.ndarray) -> np.ndarray:
    """Đầu vào BGR hoặc grayscale; đầu ra grayscale 320x128 cho PARSeq."""
    if image is None or image.size == 0:
        raise ValueError("preprocess_plate nhận ảnh rỗng hoặc None")
    gray = to_gray(image)

    perspective = four_point_transform(gray)

    deskewed = deskew(perspective)


    img = resize_plate(deskewed)

    img = denoise(img)

    img = enhance_image(img)

    assert img.shape == (IMG_H, IMG_W), (
        f"Kỳ vọng {(IMG_H, IMG_W)}, nhận được {img.shape}"
    )
    return img
