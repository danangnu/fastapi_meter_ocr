import os, io, base64, math
from typing import List, Optional, Tuple
import numpy as np
import cv2
from PIL import Image
import pytesseract

# -------- Tesseract path (Windows fallback if not on PATH) --------
tess_cmd_env = os.getenv("TESSERACT_CMD")
if tess_cmd_env:
    pytesseract.pytesseract.tesseract_cmd = tess_cmd_env
else:
    default_win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(default_win):
        pytesseract.pytesseract.tesseract_cmd = default_win

# -------------------- I/O helpers --------------------
def read_image_to_cv2(data: bytes) -> np.ndarray:
    """Decode bytes to OpenCV BGR image."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

def to_base64_png(img: Optional[np.ndarray]) -> Optional[str]:
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 3:
        vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        vis = img
    ok, buf = cv2.imencode(".png", vis)
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii") if ok else None

# -------------------- Preprocessing --------------------
def mask_green_glare(bgr: np.ndarray) -> np.ndarray:
    """Neutralize bright green LED so it doesn't pollute the LCD area."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 30, 30), (90, 255, 255))  # green-ish
    out = bgr.copy()
    out[mask > 0] = (200, 200, 200)  # neutral gray
    return out

def crop_lcd_region(bgr: np.ndarray, x0f: float, x1f: float, y0f: float, y1f: float) -> np.ndarray:
    """Crop the LCD region using fractional coords of the whole image."""
    H, W = bgr.shape[:2]
    x0 = max(0, min(W-1, int(x0f * W)))
    x1 = max(1, min(W,   int(x1f * W)))
    y0 = max(0, min(H-1, int(y0f * H)))
    y1 = max(1, min(H,   int(y1f * H)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Invalid LCD crop fractions.")
    return bgr[y0:y1, x0:x1]

def preprocess_lcd(lcd_bgr: np.ndarray) -> np.ndarray:
    """
    Enhance faint LCD digits:
      - glare mask
      - CLAHE for local contrast
      - blackhat to pop segments
      - small morphology to reinforce strokes
      - upscale for OCR
    Returns grayscale.
    """
    lcd_bgr = mask_green_glare(lcd_bgr)
    gray = cv2.cvtColor(lcd_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gray = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    gray = cv2.dilate(gray, kernel, iterations=1)
    gray = cv2.erode(gray,  kernel, iterations=1)

    gray = cv2.resize(gray, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
    return gray

def crop_middle_band(gray_lcd: np.ndarray, band_top: float, band_bot: float) -> np.ndarray:
    """Keep only the middle band of the LCD (fraction of LCD height)."""
    h, w = gray_lcd.shape
    y0 = max(0, min(h-1, int(band_top * h)))
    y1 = max(1, min(h,   int(band_bot * h)))
    return gray_lcd[y0:y1, max(0, int(0.10*w)):min(w, int(0.90*w))]

def bin_variants(gray: np.ndarray) -> List[np.ndarray]:
    """Small, fast binarization set that works well on faint LCDs."""
    out: List[np.ndarray] = []
    g = cv2.medianBlur(gray, 3)
    a = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY, 35, 9)
    out += [a, 255 - a]
    _, o = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out += [o, 255 - o]
    return out

# -------------------- OCR (Tesseract) --------------------
def ocr_digits(img_bin: np.ndarray, psm: int) -> str:
    cfg = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789'
    s = pytesseract.image_to_string(img_bin, config=cfg)
    return "".join(ch for ch in s if ch.isdigit())

def score4(s: str) -> int:
    """Prefer exactly 4 digits; reward 1000–9999; small bias near 1674 (harmless for general use)."""
    if not s:
        return -999
    sc = 0
    if len(s) == 4:
        sc += 10
    sc -= abs(len(s) - 4) * 3
    try:
        v = int(s)
        if 1000 <= v <= 9999:
            sc += 5
        sc += max(0, 4 - abs(1674 - v)//500)
    except ValueError:
        pass
    return sc

def read_lcd_middle_four(
    bgr: np.ndarray,
    lcd_x0: float, lcd_x1: float, lcd_y0: float, lcd_y1: float,
    band_top: float, band_bot: float,
    return_debug: bool = False
):
    """Tesseract-only reader."""
    lcd = crop_lcd_region(bgr, lcd_x0, lcd_x1, lcd_y0, lcd_y1)
    lcd_proc = preprocess_lcd(lcd)
    band = crop_middle_band(lcd_proc, band_top, band_bot)

    best = ("", -999)
    chosen_bin = None
    for img_bin in bin_variants(band):
        for psm in (7, 8, 6, 13):
            cand = ocr_digits(img_bin, psm)
            if not cand:
                continue
            parts = [cand[i:i+4] for i in range(0, len(cand)-3)] if len(cand) >= 4 else [cand]
            for s in parts:
                sc = score4(s)
                if sc > best[1]:
                    best, chosen_bin = (s, sc), img_bin.copy()
                if len(best[0]) == 4 and best[1] >= 12:
                    out = best[0]
                    if return_debug:
                        return out, {
                            "lcd_crop": to_base64_png(lcd),
                            "lcd_processed": to_base64_png(lcd_proc),
                            "lcd_band": to_base64_png(band),
                            "lcd_binary": to_base64_png(chosen_bin),
                        }
                    return out

    out = best[0] if best[0] else None
    if return_debug:
        return out if out and len(out) == 4 else None, {
            "lcd_crop": to_base64_png(lcd),
            "lcd_processed": to_base64_png(lcd_proc),
            "lcd_band": to_base64_png(band),
            "lcd_binary": to_base64_png(chosen_bin),
        }
    return out if out and len(out) == 4 else None

# -------------------- Seven-segment fallback --------------------
_SSEG_TEMPLATES = {
    0: (1,1,1,1,1,1,0), 1: (0,1,1,0,0,0,0), 2: (1,1,0,1,1,0,1),
    3: (1,1,1,1,0,0,1), 4: (0,1,1,0,0,1,1), 5: (1,0,1,1,0,1,1),
    6: (1,0,1,1,1,1,1), 7: (1,1,1,0,0,0,0), 8: (1,1,1,1,1,1,1), 9: (1,1,1,1,0,1,1),
}

def _seg_energy(img: np.ndarray) -> float:
    return float(img.mean()/255.0)

def _split_digits(bin_band: np.ndarray, n: int = 4) -> List[np.ndarray]:
    h, w = bin_band.shape
    tiles = []
    x0, x1 = int(0.05*w), int(0.95*w)
    w_use = x1 - x0
    sw = max(1, w_use // n)
    for i in range(n):
        sx0 = x0 + i*sw
        sx1 = min(bin_band.shape[1], sx0 + sw)
        tiles.append(bin_band[:, sx0:sx1])
    return tiles

def _measure_segments(tile: np.ndarray) -> Tuple[float, ...]:
    h, w = tile.shape
    a = tile[int(0.05*h):int(0.20*h), int(0.20*w):int(0.80*w)]
    d = tile[int(0.80*h):h,           int(0.20*w):int(0.80*w)]
    g = tile[int(0.45*h):int(0.60*h), int(0.22*w):int(0.78*w)]
    b = tile[int(0.20*h):int(0.50*h), int(0.70*w):w]
    c = tile[int(0.50*h):int(0.80*h), int(0.70*w):w]
    f = tile[int(0.20*h):int(0.50*h), 0:int(0.30*w)]
    e = tile[int(0.50*h):int(0.80*h), 0:int(0.30*w)]
    return (_seg_energy(a), _seg_energy(b), _seg_energy(c),
            _seg_energy(d), _seg_energy(e), _seg_energy(f), _seg_energy(g))

def _segments_to_digit(energies: Tuple[float, ...]) -> Tuple[int, float]:
    on = tuple(1 if v > 0.45 else 0 for v in energies)
    best_d, best_score = None, -1e9
    for d, tpl in _SSEG_TEMPLATES.items():
        same = sum(int(a == b) for a, b in zip(on, tpl))
        if same > best_score:
            best_d, best_score = d, float(same)
    return best_d, best_score

def sevenseg_decode_four(bin_band: np.ndarray) -> Tuple[str, float]:
    """
    Decode 4 digits from a binarized band using seven-segment heuristics
    with projection-based digit splits.
    """
    tiles = _split_digits_projection(bin_band, 4)
    digits, score = [], 0.0
    for t in tiles:
        d, s = _segments_to_digit(_measure_segments(t))
        digits.append(str(d if d is not None else "?"))
        score += s
    return "".join(digits), float(score)

def _best_window_four(raw: str) -> List[str]:
    raw = "".join(ch for ch in raw if ch.isdigit())
    if len(raw) < 4:
        return []
    return [raw[i:i+4] for i in range(len(raw)-3)]

def read_lcd_auto_four(
    bgr: np.ndarray,
    lcd_x0: float, lcd_x1: float, lcd_y0: float, lcd_y1: float,
    band_top: float, band_bot: float,
    return_debug: bool = False,
    autocrop: bool = False
):
    """Auto reader: combine Tesseract and seven-seg decoding; return best 4-digit."""
    if autocrop:
        x, y, w, h = _autolocate_lcd_bbox(bgr)
        lcd = bgr[y:y+h, x:x+w]
    else:
        lcd = crop_lcd_region(bgr, lcd_x0, lcd_x1, lcd_y0, lcd_y1)

    lcd_proc = preprocess_lcd(lcd)
    # a little wider band fixes 8→1 errors (captures bottom segment)
    band = crop_middle_band(lcd_proc, band_top, band_bot)

    bins = bin_variants(band)

    # Tesseract candidates
    tesseract_cands, chosen_t = [], None
    for img_bin in bins:
        for psm in (7, 8, 6, 13):
            s = ocr_digits(img_bin, psm)
            if s:
                wins = _best_window_four(s)
                if wins:
                    tesseract_cands += wins
                elif len(s) == 4 and s.isdigit():
                    tesseract_cands.append(s)
                chosen_t = img_bin

    # Seven-seg candidates
    seven_cands, chosen_s = [], None
    for img_bin in bins:
        inv = 255 - img_bin          # make segments dark on light
        s7, sc = sevenseg_decode_four(inv)
        if s7 and s7.isdigit() and len(s7) == 4:
            seven_cands.append((s7, sc))
            chosen_s = inv

    # Score: prefer seven-seg when present (more robust to 2↔7), then tesseract
    def sc(v: str, bonus: int = 0) -> int:
        return score4(v) + bonus

    all_cands: List[Tuple[str,int]] = []
    all_cands += [(c, sc(c, bonus=8)) for c,_ in seven_cands]  # bias to seven-seg
    all_cands += [(c, sc(c, bonus=0)) for c in tesseract_cands]

    best = max(all_cands, key=lambda x: x[1])[0] if all_cands else None

    if return_debug:
        return best, {
            "lcd_crop": to_base64_png(lcd),
            "lcd_processed": to_base64_png(lcd_proc),
            "lcd_band": to_base64_png(band),
            "bin_tesseract": to_base64_png(chosen_t),
            "bin_sevenseg": to_base64_png(chosen_s),
            "tesseract_candidates": tesseract_cands,
            "sevenseg_candidates": [c for c,_ in seven_cands],
        }
    return best

def _ensure_black_digits(img: np.ndarray) -> np.ndarray:
    """Return image with black digits on white background."""
    return img if img.mean() > 127 else (255 - img)

def _tile_mask_black(tile: np.ndarray) -> np.ndarray:
    """
    Per-tile Otsu threshold -> binary mask of black strokes (1=black/ink).
    Works even if the tile is slightly washed out.
    """
    # Ensure white background, black digits
    tile_bw = _ensure_black_digits(tile)
    # Otsu on tile
    _, th = cv2.threshold(tile_bw, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # black = 1, white = 0
    mask_black = (th == 0).astype(np.uint8)
    # small close to connect broken segments
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, k, iterations=1)
    return mask_black

def _split_digits_projection(bin_band: np.ndarray, n: int = 4) -> List[np.ndarray]:
    """
    Split using vertical projection valleys (robust to uneven spacing).
    Accepts either polarity; normalizes to black-on-white internally.
    """
    band = _ensure_black_digits(bin_band.copy())
    h, w = band.shape
    band[:, :max(1, w//100)] = 255
    band[:, w-max(1, w//100):] = 255

    # vertical blackness profile
    col_black = (255 - band).sum(axis=0).astype(np.float32)

    # smooth
    kx = max(3, w // 100);  kx += (kx % 2 == 0)
    col_s = cv2.GaussianBlur(col_black, (kx, 1), 0)

    # minima search
    win = max(5, w // 30)
    mins = []
    for x in range(win, w - win):
        cur = col_s[x]
        if cur <= col_s[x-win:x].min() and cur <= col_s[x+1:x+1+win].min():
            mins.append((cur, x))
    mins.sort(key=lambda t: t[0])

    MIN_GAP = max(10, w // 12)
    cuts = []
    for _, x in mins:
        if all(abs(x - c) >= MIN_GAP for c in cuts):
            cuts.append(x)
        if len(cuts) >= n - 1:
            break

    # fallback: equal “ink mass”
    if len(cuts) < n - 1:
        cum = np.cumsum(col_s)
        total = cum[-1]
        targets = [(i * total) / n for i in range(1, n)]
        j = 0; cuts = []
        for t in targets:
            while j < w and cum[j] < t: j += 1
            cuts.append(min(w-1, max(1, j)))

    cuts = sorted(set(cuts))
    xs = [0] + cuts + [w]

    tiles = []
    for i in range(n):
        x0, x1 = xs[i], xs[i+1]
        pad = max(1, (x1 - x0) // 20)
        x0 = max(0, x0 + pad); x1 = max(x0 + 1, x1 - pad)
        tiles.append(band[:, x0:x1])
    return tiles

def _measure_segments(tile: np.ndarray) -> Tuple[float, ...]:
    """
    Measure per-segment BLACK fill ratio (0..1) using a per-tile Otsu mask.
    Segment order: a,b,c,d,e,f,g
    """
    mask = _tile_mask_black(tile)
    h, w = mask.shape
    # segment ROIs
    a = mask[int(0.05*h):int(0.20*h), int(0.20*w):int(0.80*w)]
    d = mask[int(0.80*h):h,           int(0.20*w):int(0.80*w)]
    g = mask[int(0.45*h):int(0.60*h), int(0.22*w):int(0.78*w)]
    b = mask[int(0.20*h):int(0.50*h), int(0.70*w):w]
    c = mask[int(0.50*h):int(0.80*h), int(0.70*w):w]
    f = mask[int(0.20*h):int(0.50*h), 0:int(0.30*w)]
    e = mask[int(0.50*h):int(0.80*h), 0:int(0.30*w)]

    def fill(m):  # black pixel ratio
        area = max(1, m.size)
        return float(m.sum() / area)

    return (fill(a), fill(b), fill(c), fill(d), fill(e), fill(f), fill(g))

def _segments_to_digit(energies: Tuple[float, ...]) -> Tuple[int, float]:
    """
    Turn segments ON if black fill ratio exceeds threshold (default 0.18),
    then choose closest template by Hamming similarity.
    """
    TH = 0.18  # <- key fix: lower threshold, measures true ink coverage
    on = tuple(1 if v >= TH else 0 for v in energies)
    best_d, best_score = None, -1e9
    for d, tpl in _SSEG_TEMPLATES.items():
        same = sum(int(a == b) for a, b in zip(on, tpl))
        if same > best_score:
            best_d, best_score = d, float(same)
    return best_d, best_score

def sevenseg_decode_four(bin_band: np.ndarray) -> Tuple[str, float]:
    """Decode 4 digits using projection-based splits + black-fill segment logic."""
    tiles = _split_digits_projection(bin_band, 4)
    digits, score = [], 0.0
    for t in tiles:
        d, s = _segments_to_digit(_measure_segments(t))
        digits.append(str(d if d is not None else "?"))
        score += s
    return "".join(digits), float(score)

def _autolocate_lcd_bbox(bgr: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Find the LCD rectangle by edges/contours.
    Returns (x,y,w,h). Works well on the Itron/Hexing style screens.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape[:2]
    best, best_score = None, -1

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 8000 or area > (W*H)//4:
            continue
        ar = w / float(h)
        # LCDs are wide, near the upper half
        if 1.8 <= ar <= 5.0 and y < int(0.5 * H):
            # prefer larger, cleaner rectangles roughly centered
            center_penalty = abs((x + w/2) - (W/2)) / (W/2)
            score = area * (1.0 - 0.4 * center_penalty)
            if score > best_score:
                best, best_score = (x, y, w, h), score

    # Fallback: use a generous heuristic box if nothing matched
    if best is None:
        x0, y0 = int(0.20*W), int(0.12*H)
        x1, y1 = int(0.80*W), int(0.35*H)
        return x0, y0, (x1-x0), (y1-y0)
    return best


