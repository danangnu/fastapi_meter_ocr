import os
import io
from typing import List, Tuple
import numpy as np
import cv2
from PIL import Image
import pytesseract

# Configure Tesseract (Windows fallback)
tess_cmd_env = os.getenv("TESSERACT_CMD")
if tess_cmd_env:
    pytesseract.pytesseract.tesseract_cmd = tess_cmd_env
else:
    default_win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(default_win):
        pytesseract.pytesseract.tesseract_cmd = default_win

DIGITS_CONFIG = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'


def read_image_to_cv2(data: bytes) -> np.ndarray:
    """Decode bytes to OpenCV (BGR) image."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def preprocess_for_digits(img_bgr: np.ndarray) -> np.ndarray:
    """Binary image optimized for digit OCR."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 35, 9
    )
    return thr


def ocr_digits_from_bin(bin_img: np.ndarray) -> str:
    """Run Tesseract on binary image and keep digits only."""
    inv = 255 - bin_img  # dark text on light bg
    text = pytesseract.image_to_string(inv, config=DIGITS_CONFIG)
    return "".join(ch for ch in text if ch.isdigit())


def find_candidate_boxes(bin_img: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Heuristic to find meter-display-like boxes."""
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = bin_img.shape
    boxes: List[Tuple[int, int, int, int]] = []
    for c in contours:
        x, y, wc, hc = cv2.boundingRect(c)
        area = wc * hc
        if area < 5000 or area > (h * w) / 3:  # size filter
            continue
        ar = wc / float(hc)
        if 0.8 <= ar <= 3.5:  # aspect ratio filter
            boxes.append((x, y, wc, hc))
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes[:10]
