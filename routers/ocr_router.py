from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from services.ocr_service import (
    read_image_to_cv2,
    read_lcd_middle_four,
    read_lcd_auto_four,
)

router = APIRouter(prefix="/ocr", tags=["OCR"])

@router.post("")
async def ocr_lcd(
    image: UploadFile = File(...),
    mode: str = Query("auto", regex="^(auto|tesseract|sevenseg)$"),
    # sensible general defaults; can be overridden
    lcd_x0: float = Query(0.18, ge=0.0, le=1.0),
    lcd_x1: float = Query(0.78, ge=0.0, le=1.0),
    lcd_y0: float = Query(0.15, ge=0.0, le=1.0),
    lcd_y1: float = Query(0.40, ge=0.0, le=1.0),
    band_top: float = Query(0.40, ge=0.0, le=1.0),   # widened band
    band_bot: float = Query(0.95, ge=0.0, le=1.0),
    autocrop: bool = Query(True, description="Auto-detect LCD rectangle"),
    debug: bool = Query(False, description="Include base64 previews")
):
    data = await image.read()
    bgr = read_image_to_cv2(data)

    if mode == "auto":
        val, dbg = read_lcd_auto_four(
            bgr, lcd_x0, lcd_x1, lcd_y0, lcd_y1,
            band_top, band_bot, return_debug=debug, autocrop=autocrop
        )
    elif mode == "tesseract":
        # manual crop only (tesseract path unchanged)
        val, dbg = read_lcd_middle_four(
            bgr, lcd_x0, lcd_x1, lcd_y0, lcd_y1,
            band_top, band_bot, return_debug=debug
        )
    else:
        # keep using auto (it includes seven-seg), but honor autocrop
        val, dbg = read_lcd_auto_four(
            bgr, lcd_x0, lcd_x1, lcd_y0, lcd_y1,
            band_top, band_bot, return_debug=debug, autocrop=autocrop
        )

    if not val:
        raise HTTPException(status_code=422, detail="Could not confidently read a 4-digit LCD value.")
    return {"reading": val, "debug": dbg if debug else None}

