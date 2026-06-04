"""Document accuracy gate — runs after OCR/handwriting, before Gemini mapping."""

MIN_PAGE_TEXT_CHARS = 20
MIN_OCR_CONFIDENCE = 0.55
MIN_QUALITY_SCORE = 0.50
MIN_BLUR_SCORE = 80


def _page_text(page: dict) -> str:
    return ((page.get("ocr") or {}).get("text") or "").strip()


def _preprocess_metrics(page: dict) -> dict:
    preprocessing = page.get("preprocessing") or {}
    metrics = preprocessing.get("metrics") or {}
    analysis = page.get("analysis") or {}
    blur_score = metrics.get("blur_score")
    if blur_score is None:
        blur_score = analysis.get("blur_score", 999)
    return {"blur_score": blur_score}


def evaluate_page(page: dict, pdf_intel: dict | None = None) -> dict:
    """Per-page accuracy assessment."""
    del pdf_intel  # reserved for future routing-aware rules

    ocr = page.get("ocr") or {}
    handwriting = page.get("handwriting") or {}
    metrics = _preprocess_metrics(page)
    page_text = _page_text(page)

    reasons = []

    if not page_text or len(page_text) < MIN_PAGE_TEXT_CHARS:
        reasons.append("insufficient_text")

    if ocr.get("warning") == "low-quality":
        reasons.append("ocr_low_quality")

    confidence = float(ocr.get("confidence") or 0.0)
    if ocr.get("source") != "native" and confidence < MIN_OCR_CONFIDENCE:
        reasons.append("ocr_low_confidence")

    quality_score = float(ocr.get("quality_score") or 0.0)
    if ocr.get("source") != "native" and quality_score < MIN_QUALITY_SCORE:
        reasons.append("ocr_low_quality_score")

    if handwriting.get("manual_review"):
        reasons.append("handwriting_review")

    blur_score = float(metrics.get("blur_score") or 999)
    if blur_score < MIN_BLUR_SCORE:
        reasons.append("image_too_blurry")

    if "insufficient_text" in reasons:
        status = "reject"
        mapping_allowed = False
    elif reasons:
        status = "review"
        mapping_allowed = False
    else:
        status = "auto_accept"
        mapping_allowed = True

    text_source = "native" if ocr.get("source") == "native" else "ocr"

    return {
        "status": status,
        "mapping_allowed": mapping_allowed,
        "text_source": text_source,
        "reasons": reasons,
    }


def evaluate_document(pages: list, pdf_intel: dict | None = None) -> dict:
    """Document-level assessment — any blocked page blocks mapping."""
    if not pages:
        return {
            "status": "reject",
            "mapping_allowed": False,
            "text_source": "none",
            "reasons": ["insufficient_text"],
            "pages": [],
        }

    page_evals = [evaluate_page(page, pdf_intel) for page in pages]
    all_reasons = sorted({
        reason
        for pe in page_evals
        for reason in pe.get("reasons", [])
    })

    mapping_allowed = all(pe.get("mapping_allowed") for pe in page_evals)

    if not mapping_allowed:
        if "insufficient_text" in all_reasons:
            status = "reject"
        else:
            status = "review"
    else:
        status = "auto_accept"

    text_sources = {pe.get("text_source") for pe in page_evals}
    if text_sources == {"native"}:
        text_source = "native"
    elif "native" in text_sources:
        text_source = "mixed"
    else:
        text_source = "ocr"

    return {
        "status": status,
        "mapping_allowed": mapping_allowed,
        "text_source": text_source,
        "reasons": all_reasons,
        "pages": page_evals,
    }
