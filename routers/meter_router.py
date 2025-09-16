from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form
from services.meter_service import (
    read_image_to_cv2,
    preprocess_for_digits,
    ocr_digits_from_bin,
    find_candidate_boxes,
)

router = APIRouter(prefix="/ocr", tags=["OCR"])


@router.post("")
async def ocr_full_image(image: UploadFile = File(...)):
    data = await image.read()
    img = read_image_to_cv2(data)
    bin_img = preprocess_for_digits(img)
    digits = ocr_digits_from_bin(bin_img)
    return {"digits": digits, "length": len(digits)}


@router.post("/detect")
async def ocr_detect_boxes(
    image: UploadFile = File(...),
    min_len: int = Form(5),
):
    """Detect candidate boxes and OCR each. Returns boxes + per-box digits."""
    data = await image.read()
    img = read_image_to_cv2(data)
    bin_img = preprocess_for_digits(img)
    boxes = find_candidate_boxes(bin_img)

    results = []
    for (x, y, w, h) in boxes:
        # Crop with small padding
        x0 = max(0, x - 6)
        y0 = max(0, y - 6)
        x1 = min(img.shape[1], x + w + 6)
        y1 = min(img.shape[0], y + h + 6)

        roi = img[y0:y1, x0:x1]
        # Reuse the same preprocessing/OCR
        roi_bin = preprocess_for_digits(roi)
        txt = ocr_digits_from_bin(roi_bin)

        if len(txt) >= min_len:
            results.append({
                "box": {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)},
                "digits": txt,
                "length": len(txt)
            })

    # Fallback to whole image if no candidates pass min_len
    if not results:
        whole = ocr_digits_from_bin(bin_img)
        results.append({"box": None, "digits": whole, "length": len(whole)})

    return {"candidates": results}
