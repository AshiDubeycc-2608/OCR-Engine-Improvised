"""OCR helpers: preprocessing + fallback OCR using EasyOCR or Florence-2."""

import os
import time
import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# OCR ENGINE SELECTOR (.env)
# Set OCR_ENGINE or OCR_MODEL to one of:
#   easyocr | florence | microsoft/Florence-2-large-ft
# Optional: FLORENCE_MODEL_ID=microsoft/Florence-2-large-ft
# =============================================================================

FLORENCE_TASK = "<OCR>"
DEFAULT_FLORENCE_MODEL_ID = "microsoft/Florence-2-large-ft"

_OCR_ENGINE_ALIASES = {
    "easyocr": "easyocr",
    "easy": "easyocr",
    "florence": "florence",
    "florence-2": "florence",
    "florence-2-large-ft": "florence",
    "microsoft/florence-2-large-ft": "florence",
}


def _normalize_ocr_engine(name: str) -> str:
    key = (name or "easyocr").strip().lower()
    return _OCR_ENGINE_ALIASES.get(key, key)


OCR_ENGINE = _normalize_ocr_engine(
    os.getenv("OCR_ENGINE") or os.getenv("OCR_MODEL") or "easyocr"
)
FLORENCE_MODEL_ID = os.getenv("FLORENCE_MODEL_ID", DEFAULT_FLORENCE_MODEL_ID)

try:
    import easyocr
except Exception:
    easyocr = None

try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None

from root.preprocessing import preprocess_document
from root.pdf_analyzer import MIN_TEXT_CHARS

PADDLE = None
EASY = None
FLORENCE_MODEL = None
FLORENCE_PROCESSOR = None
FLORENCE_DEVICE = None
_OCR_ENGINE_INITIALIZED = False


def _init_easyocr():
    global EASY
    if EASY is not None or easyocr is None:
        return
    try:
        use_gpu = os.getenv("EASYOCR_GPU", "false").strip().lower() in ("1", "true", "yes")
        EASY = easyocr.Reader(["en"], gpu=use_gpu)
        print("[INFO] EasyOCR initialized")
    except Exception as exc:
        print(f"[WARNING] EasyOCR initialization failed: {exc}")
        EASY = None


def _init_florence():
    global FLORENCE_MODEL, FLORENCE_PROCESSOR, FLORENCE_DEVICE
    if FLORENCE_MODEL is not None:
        return
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "Florence-2 requires: pip install transformers accelerate timm einops"
        ) from exc

    try:
        FLORENCE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if FLORENCE_DEVICE == "cuda" else torch.float32
        FLORENCE_PROCESSOR = AutoProcessor.from_pretrained(
            FLORENCE_MODEL_ID,
            trust_remote_code=True,
        )
        FLORENCE_MODEL = AutoModelForCausalLM.from_pretrained(
            FLORENCE_MODEL_ID,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(FLORENCE_DEVICE)
        FLORENCE_MODEL.eval()
        print(f"[INFO] Florence-2 loaded: {FLORENCE_MODEL_ID} on {FLORENCE_DEVICE}")
    except Exception as exc:
        print(f"[WARNING] Florence-2 initialization failed: {exc}")
        FLORENCE_MODEL = None
        FLORENCE_PROCESSOR = None
        raise


def _ensure_ocr_engine_initialized():
    global _OCR_ENGINE_INITIALIZED
    if _OCR_ENGINE_INITIALIZED:
        return
    if OCR_ENGINE == "easyocr":
        _init_easyocr()
    elif OCR_ENGINE == "florence":
        _init_florence()
    else:
        raise ValueError(
            f"Unknown OCR_ENGINE '{OCR_ENGINE}'. "
            "Set OCR_ENGINE=easyocr or OCR_ENGINE=florence in .env"
        )
    _OCR_ENGINE_INITIALIZED = True


print(f"[INFO] OCR engine configured: {OCR_ENGINE}")

def clean_ocr_text(text):
    """Return single-line cleaned OCR text"""
    if text is None:
        return ""
    return " ".join(str(text).replace("\x0c", " ").replace("\n", " ").split()).strip()

DOMAIN_KEYWORDS = (
    "kwh", "invoice", "gcv", "consumption", "units", "bill",
    "meter", "energy", "fuel", "emission", "consent", "pollution",
)

MIN_OCR_TOKENS = 5
MIN_OCR_CONFIDENCE = 0.40
MIN_COMPOSITE_QUALITY = 0.40


def estimate_text_quality(text):
    """Return composite quality score for ESG/utility OCR text."""
    if not text:
        return 0.0

    total = len(text)
    alpha = sum(c.isalnum() for c in text)
    char_ratio = alpha / max(total, 1)

    tokens = text.split()
    token_count = len(tokens)
    token_score = min(token_count / max(MIN_OCR_TOKENS, 1), 1.0)

    digits = sum(c.isdigit() for c in text)
    digit_ratio = digits / max(total, 1)
    digit_score = min(digit_ratio * 5, 1.0)

    lower_text = text.lower()
    keyword_hits = sum(1 for kw in DOMAIN_KEYWORDS if kw in lower_text)
    keyword_score = min(keyword_hits / 3, 1.0)

    composite = (
        0.40 * char_ratio
        + 0.25 * token_score
        + 0.20 * digit_score
        + 0.15 * keyword_score
    )
    return round(composite, 4)

def run_paddle_ocr(image):
    """Run PaddleOCR on an image and return normalized result"""
    if PADDLE is None:
        raise ImportError("paddleocr not installed")
    
    # Convert grayscale to BGR if needed (new PaddleOCR requires 3-channel images)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    start = time.time()
    try:
        # Try without angle classification first (cls=False) due to PIR compatibility issues
        results = PADDLE.ocr(image, cls=False)
    except Exception as e1:
        try:
            results = PADDLE.ocr(image)
        except Exception as e2:
            raise RuntimeError(f"PaddleOCR failed: {e1} | {e2}")
    
    lines, confs = [], []
    if results:
        for page in results:
            for item in page:
                try:
                    txt = item[1][0]
                    sc = float(item[1][1])
                    lines.append(txt)
                    confs.append(sc)
                except Exception:
                    continue
    text = clean_ocr_text(" ".join(lines))
    conf = float(np.mean(confs)) if confs else 0.0
    return {"success": True, "model": "paddle", "text": text, "confidence": round(conf,4), "quality_score": estimate_text_quality(text), "time": round(time.time()-start,2)}

def run_easyocr(image):
    """Run EasyOCR on an image and return normalized result"""
    _ensure_ocr_engine_initialized()
    if EASY is None:
        raise ImportError("easyocr not installed or failed to initialize")
    start = time.time()

    # Keep paragraph mode off so EasyOCR returns confidence values.
    # With paragraph=True EasyOCR can return only (box, text), and the old
    # parser silently skipped every detected line because item[2] was missing.
    results = EASY.readtext(image, detail=1, paragraph=False)

    lines, confs = [], []
    for item in results:
        try:
            if len(item) >= 3:
                txt = item[1]
                sc = float(item[2])
                lines.append(txt)
                confs.append(sc)
            elif len(item) >= 2:
                lines.append(item[1])
        except Exception:
            continue
    text = clean_ocr_text(" ".join(lines))
    conf = float(np.mean(confs)) if confs else 0.0
    return {"success": True, "model": "easyocr", "text": text, "confidence": round(conf,4), "quality_score": estimate_text_quality(text), "time": round(time.time()-start,2)}


def _numpy_to_pil(image):
    """Convert OpenCV BGR/grayscale array to RGB PIL Image."""
    if len(image.shape) == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    from PIL import Image
    return Image.fromarray(rgb)


def run_florence_ocr(image):
    """Run Florence-2 OCR on an image and return normalized result."""
    _ensure_ocr_engine_initialized()
    if FLORENCE_MODEL is None or FLORENCE_PROCESSOR is None:
        raise ImportError(
            f"Florence-2 not loaded. Set OCR_ENGINE=florence in .env and install "
            f"transformers accelerate timm einops (model: {FLORENCE_MODEL_ID})"
        )

    import torch

    start = time.time()
    pil_image = _numpy_to_pil(image)
    width, height = pil_image.size

    inputs = FLORENCE_PROCESSOR(
        text=FLORENCE_TASK,
        images=pil_image,
        return_tensors="pt",
    ).to(FLORENCE_DEVICE)

    with torch.no_grad():
        generated_ids = FLORENCE_MODEL.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=int(os.getenv("FLORENCE_MAX_NEW_TOKENS", "1024")),
            num_beams=3,
            do_sample=False,
        )

    generated_text = FLORENCE_PROCESSOR.batch_decode(
        generated_ids,
        skip_special_tokens=False,
    )[0]
    parsed = FLORENCE_PROCESSOR.post_process_generation(
        generated_text,
        task=FLORENCE_TASK,
        image_size=(width, height),
    )
    raw_text = parsed.get(FLORENCE_TASK, "")
    if isinstance(raw_text, list):
        raw_text = " ".join(str(item) for item in raw_text)
    text = clean_ocr_text(str(raw_text))

    quality_score = estimate_text_quality(text)
    confidence = round(min(0.95, 0.55 + quality_score * 0.4), 4) if text else 0.0

    return {
        "success": True,
        "model": FLORENCE_MODEL_ID,
        "text": text,
        "confidence": confidence,
        "quality_score": quality_score,
        "time": round(time.time() - start, 2),
    }


def is_valid_ocr_result(res):
    """Return True if OCR result meets quality thresholds"""
    if not res or not res.get("success"):
        return False
    text = res.get("text", "")
    if len(text) < 5:
        return False
    if len(text.split()) < MIN_OCR_TOKENS:
        return False
    if res.get("confidence", 0.0) < MIN_OCR_CONFIDENCE:
        return False
    if res.get("quality_score", 0.0) < MIN_COMPOSITE_QUALITY:
        return False
    return True

def run_fallback_ocr(processed_image, order=None):
    """Run OCR engines in order and return first acceptable result."""
    order = order or [OCR_ENGINE]
    errors = []
    best_low_quality = None
    for m in order:
        engine = _normalize_ocr_engine(m)
        try:
            if engine == "paddle":
                r = run_paddle_ocr(processed_image)
            elif engine == "easyocr":
                r = run_easyocr(processed_image)
            elif engine == "florence":
                r = run_florence_ocr(processed_image)
            else:
                errors.append(f"{m}: unknown engine")
                continue
            if is_valid_ocr_result(r):
                return r
            if r.get("text"):
                if best_low_quality is None:
                    best_low_quality = r
                else:
                    current_score = (
                        r.get("confidence", 0.0),
                        r.get("quality_score", 0.0),
                        len(r.get("text", "")),
                    )
                    best_score = (
                        best_low_quality.get("confidence", 0.0),
                        best_low_quality.get("quality_score", 0.0),
                        len(best_low_quality.get("text", "")),
                    )
                    if current_score > best_score:
                        best_low_quality = r
            errors.append(f"{m}: low-quality")
        except Exception as e:
            errors.append(f"{m}: {e}")

    if best_low_quality is not None:
        best_low_quality = dict(best_low_quality)
        best_low_quality["warning"] = "low-quality"
        best_low_quality["error"] = " | ".join(errors)
        return best_low_quality

    return {"success": False, "model": None, "text": "", "confidence":0.0, "quality_score":0.0, "error":" | ".join(errors)}

def process_document_ocr(image, order=None):
    """Preprocess image and run fallback OCR"""
    pre = preprocess_document(image)
    final_img = pre.get("final")
    ocr = run_fallback_ocr(final_img, order)
    return {"preprocessing": pre, "ocr_result": ocr}


def _empty_preprocessing():
    """Placeholder preprocessing payload for native-text pages without images."""
    blank = np.zeros((1, 1), dtype=np.uint8)
    return {
        "original_gray": blank,
        "enhanced_gray": blank,
        "binary": blank,
        "processed": blank,
        "final": blank,
        "metrics": {
            "blur_score": 0.0,
            "noise_score": 0.0,
            "low_contrast": False,
            "shadow_detected": False,
            "skew_angle": 0.0,
            "orientation_corrected": False,
            "orientation_angle": 0,
        },
    }


def _native_ocr_result(text):
    """Synthetic OCR result for pdfplumber-extracted native PDF text."""
    cleaned = clean_ocr_text(text)
    return {
        "success": True,
        "model": "pdfplumber",
        "source": "native",
        "text": cleaned,
        "confidence": 1.0,
        "quality_score": estimate_text_quality(cleaned),
    }


def _build_page_entries(loaded):
    """Resolve page numbers from native text and/or rendered page images."""
    native_text = loaded.get("native_text_by_page") or {}
    page_images = loaded.get("page_images_by_num") or {}

    if not page_images and loaded.get("images"):
        page_images = {
            page_num: image
            for page_num, image in enumerate(loaded["images"], start=1)
        }

    page_nums = sorted(set(native_text.keys()) | set(page_images.keys()))
    if not page_nums:
        return []

    entries = []
    for page_num in page_nums:
        entries.append({
            "page_num": page_num,
            "image": page_images.get(page_num),
            "native_text": native_text.get(page_num, "").strip(),
        })
    return entries


def process_loaded_file(loaded, order=None):
    """Process loaded file dict and return pages with ocr and metrics"""
    if not isinstance(loaded, dict):
        raise ValueError("loaded must be a dict")

    page_entries = _build_page_entries(loaded)
    if not page_entries:
        raise ValueError("loaded must contain page images and/or native PDF text")

    metadata = loaded.get("metadata") or {}
    source_type = metadata.get("file_type", "unknown")
    pages = []

    for entry in page_entries:
        page_num = entry["page_num"]
        img = entry["image"]
        native_text = entry["native_text"]

        if native_text and len(native_text) >= MIN_TEXT_CHARS:
            pre = _empty_preprocessing()
            ocr = _native_ocr_result(native_text)
            analysis = {
                "width": 0,
                "height": 0,
                "blur_score": 0.0,
                "brightness": 0.0,
                "contrast": 0.0,
                "noise_level": 0.0,
                "skew_angle": 0.0,
                "shadow_detected": False,
            }
        elif img is not None:
            out = process_document_ocr(img, order)
            pre = out["preprocessing"]
            ocr = out["ocr_result"]
            analysis = {
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "blur_score": pre["metrics"]["blur_score"],
                "brightness": float(np.mean(pre["original_gray"])),
                "contrast": float(np.std(pre["original_gray"])),
                "noise_level": pre["metrics"]["noise_score"],
                "skew_angle": pre["metrics"]["skew_angle"],
                "shadow_detected": pre["metrics"]["shadow_detected"],
            }
        elif native_text:
            pre = _empty_preprocessing()
            ocr = _native_ocr_result(native_text)
            analysis = {
                "width": 0,
                "height": 0,
                "blur_score": 0.0,
                "brightness": 0.0,
                "contrast": 0.0,
                "noise_level": 0.0,
                "skew_angle": 0.0,
                "shadow_detected": False,
            }
        else:
            continue

        pages.append({
            "page_num": page_num,
            "analysis": analysis,
            "steps_done": [],
            "source_type": source_type,
            "decision": {},
            "ocr": ocr,
            "preprocessing": pre,
        })

    return {
        "pages": pages,
        "page_count": len(pages),
        "metadata": metadata,
        "pdf_intelligence": loaded.get("pdf_intelligence"),
    }
