import os
import io
from typing import List
import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import pytesseract

app = FastAPI(title="Meter OCR API", version="1.0.0")

# Enable CORS (adjust in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def preprocess_for_digits(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 35, 9
    )
    return thr


def ocr_digits_from_bin(bin_img: np.ndarray) -> str:
    inv = 255 - bin_img
    text = pytesseract.image_to_string(inv, config=DIGITS_CONFIG)
    return "".join(ch for ch in text if ch.isdigit())


def find_candidate_boxes(bin_img: np.ndarray) -> List[tuple]:
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = bin_img.shape
    boxes = []
    for c in contours:
        x, y, wc, hc = cv2.boundingRect(c)
        area = wc * hc
        if area < 5000 or area > (h * w) / 3:
            continue
        ar = wc / float(hc)
        if 0.8 <= ar <= 3.5:
            boxes.append((x, y, wc, hc))
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes[:10]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ocr")
async def ocr_full_image(image: UploadFile = File(...)):
    data = await image.read()
    img = read_image_to_cv2(data)
    bin_img = preprocess_for_digits(img)
    digits = ocr_digits_from_bin(bin_img)
    return {"digits": digits, "length": len(digits)}


@app.post("/ocr/detect")
async def ocr_detect_boxes(image: UploadFile = File(...), min_len: int = Form(5)):
    data = await image.read()
    img = read_image_to_cv2(data)
    bin_img = preprocess_for_digits(img)
    boxes = find_candidate_boxes(bin_img)

    results = []
    for (x, y, w, h) in boxes:
        roi = img[y:y+h, x:x+w]
        roi = cv2.resize(roi, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        roi_bin = preprocess_for_digits(roi)
        txt = ocr_digits_from_bin(roi_bin)
        if len(txt) >= min_len:
            results.append({"box": {"x": x, "y": y, "w": w, "h": h}, "digits": txt})

    if not results:
        whole = ocr_digits_from_bin(bin_img)
        results.append({"box": None, "digits": whole})

    return {"candidates": results}


@app.get("/")
def root():
    return {"message": "Use POST /ocr or /ocr/detect. See /docs for API UI."}
