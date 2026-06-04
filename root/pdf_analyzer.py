import fitz
import pdfplumber
import numpy as np
import cv2
import io
import zipfile
import os
from pathlib import Path
from datetime import datetime

# Minimum character count to treat a page as text-bearing
MIN_TEXT_CHARS = 20

# Minimum image pixel area to count as a real embedded image
MIN_IMAGE_AREA = 5000

# Confidence thresholds for PDF type routing decisions
PDF_TYPE_CONFIDENCE = {
    "text_only"     : 0.90,
    "image_based"   : 0.85,
    "mixed"         : 0.70,
    "table_heavy"   : 0.80,
    "embedded_files": 1.00,
}

# Count extractable characters on a single fitz page
def _count_page_text(page) -> int:
    text = page.get_text("text")
    return len(text.strip())


# Count real embedded images on a single fitz page
def _count_page_images(page) -> int:
    image_list = page.get_images(full=True)
    count = 0
    for img_ref in image_list:
        xref = img_ref[0]
        try:
            base_image = page.parent.extract_image(xref)
            w = base_image.get("width", 0)
            h = base_image.get("height", 0)
            if w * h >= MIN_IMAGE_AREA:
                count += 1
        except Exception:
            pass
    return count


# Detect horizontal and vertical line count via pdfplumber on one page
def _count_page_lines(plumber_page) -> dict:
    h_lines = 0
    v_lines = 0
    try:
        for line in plumber_page.lines:
            dy = abs(line.get("y1", 0) - line.get("y0", 0))
            dx = abs(line.get("x1", 0) - line.get("x0", 0))
            if dx > 20 and dy < 3:
                h_lines += 1
            elif dy > 20 and dx < 3:
                v_lines += 1
    except Exception:
        pass
    return {"horizontal": h_lines, "vertical": v_lines}


# Extract all tables from a single pdfplumber page
def _extract_page_tables(plumber_page) -> list:
    tables = []
    try:
        raw_tables = plumber_page.extract_tables()
        for tbl in raw_tables:
            if tbl and len(tbl) > 1:
                headers = tbl[0] if tbl[0] else []
                rows    = tbl[1:] if len(tbl) > 1 else []
                tables.append({
                    "headers"   : [str(h).strip() if h else "" for h in headers],
                    "rows"      : [
                        [str(c).strip() if c else "" for c in row]
                        for row in rows
                    ],
                    "row_count" : len(rows),
                    "col_count" : len(headers),
                })
    except Exception:
        pass
    return tables


# Analyze one page and return a compact summary dict
def _analyze_single_page(fitz_page, plumber_page, page_num: int) -> dict:
    text_chars  = _count_page_text(fitz_page)
    image_count = _count_page_images(fitz_page)
    line_counts = _count_page_lines(plumber_page)
    tables      = _extract_page_tables(plumber_page)

    has_text   = text_chars >= MIN_TEXT_CHARS
    has_images = image_count > 0
    has_tables = len(tables) > 0
    has_lines  = (line_counts["horizontal"] + line_counts["vertical"]) >= 4

    return {
        "page_num"    : page_num,
        "text_chars"  : text_chars,
        "image_count" : image_count,
        "line_counts" : line_counts,
        "tables"      : tables,
        "has_text"    : has_text,
        "has_images"  : has_images,
        "has_tables"  : has_tables,
        "has_lines"   : has_lines,
    }


# Analyze entire PDF content and return per-page + aggregate metrics
def analyze_pdf_content(pdf_path: str) -> dict:
    pdf_path    = str(pdf_path)
    page_data   = []
    fitz_doc    = fitz.open(pdf_path)
    total_pages = fitz_doc.page_count

    with pdfplumber.open(pdf_path) as plumber_doc:
        for page_num in range(total_pages):
            fitz_page    = fitz_doc[page_num]
            plumber_page = plumber_doc.pages[page_num]
            page_summary = _analyze_single_page(
                fitz_page, plumber_page, page_num + 1)
            page_data.append(page_summary)

    fitz_doc.close()

    # Aggregate across all pages
    total_text_chars  = sum(p["text_chars"]  for p in page_data)
    total_images      = sum(p["image_count"] for p in page_data)
    pages_with_text   = sum(1 for p in page_data if p["has_text"])
    pages_with_images = sum(1 for p in page_data if p["has_images"])
    pages_with_tables = sum(1 for p in page_data if p["has_tables"])
    all_tables        = []
    for p in page_data:
        all_tables.extend(p["tables"])

    # Check for embedded files
    embedded = _list_embedded_files(pdf_path)

    return {
        "pdf_path"          : pdf_path,
        "total_pages"       : total_pages,
        "total_text_chars"  : total_text_chars,
        "total_images"      : total_images,
        "pages_with_text"   : pages_with_text,
        "pages_with_images" : pages_with_images,
        "pages_with_tables" : pages_with_tables,
        "pages"             : page_data,
        "all_tables"        : all_tables,
        "embedded_files"    : embedded,
        "has_embedded_files": len(embedded) > 0,
        "analyzed_at"       : datetime.now().isoformat(),
    }



# Detect file type from raw bytes using magic bytes
def _detect_file_type_from_bytes(data: bytes) -> str:
    if data[:4] == b'%PDF':
        return "pdf"
    if data[:2] in (b'PK', ):
        # Could be xlsx, docx, or zip — check internal structure
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names = z.namelist()
                if any("xl/" in n for n in names):
                    return "xlsx"
                if any("word/" in n for n in names):
                    return "docx"
                return "zip"
        except Exception:
            return "zip"
    if data[:8] == b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1':
        return "xls_or_doc"
    if data[:3] == b'\xff\xd8\xff':
        return "jpeg"
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return "png"
    if data[:4] == b'GIF8':
        return "gif"
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return "webp"
    return "unknown"


# List all embedded files in a PDF without extracting them
def _list_embedded_files(pdf_path: str) -> list:
    """FIX BUG-12: use context manager so doc always closed."""
    results = []
    try:
        with fitz.open(str(pdf_path)) as fitz_doc:
            for i in range(fitz_doc.embfile_count()):
                info = fitz_doc.embfile_info(i)
                name = info.get("filename", f"embedded_{i}")
                size = info.get("size", 0)
                ext  = Path(name).suffix.lower().lstrip(".")
                results.append({
                    "source"    : "embedded_stream",
                    "index"     : i,
                    "file_name" : name,
                    "file_type" : ext if ext else "unknown",
                    "size_bytes": size,
                })
    except Exception:
        pass
    return results
 
 
# ── FIX BUG-13: classify_pdf_type() — reordered rules ────────────────────
 
def classify_pdf_type(analysis: dict) -> dict:
    """
    FIX BUG-13: text_only check moved BEFORE table_heavy.
    A document that is 80%+ text with some tables is still text_only,
    not table_heavy — pdfplumber can extract its text directly.
    """
    total_pages       = max(analysis["total_pages"], 1)
    pages_with_text   = analysis["pages_with_text"]
    pages_with_images = analysis["pages_with_images"]
    pages_with_tables = analysis["pages_with_tables"]
    has_embedded      = analysis["has_embedded_files"]
    embedded_files    = analysis["embedded_files"]
 
    text_ratio  = pages_with_text   / total_pages
    image_ratio = pages_with_images / total_pages
    table_ratio = pages_with_tables / total_pages
 
    # Rule 1 — embedded non-PDF files (highest priority)
    if has_embedded:
        embedded_types = [f["file_type"] for f in embedded_files]
        return {
            "primary_type"  : "embedded_files",
            "confidence"    : 1.00,
            "routing_action": "extract_embedded_files",
            "text_ratio"    : round(text_ratio, 3),
            "image_ratio"   : round(image_ratio, 3),
            "table_ratio"   : round(table_ratio, 3),
            "embedded_types": embedded_types,
            "notes": f"PDF contains {len(embedded_files)} embedded file(s): "
                     + ", ".join(embedded_types),
        }
 
    # Rule 2 — pure digital text PDF (FIX BUG-13: was Rule 3, now Rule 2)
    if text_ratio >= 0.8 and image_ratio < 0.2:
        return {
            "primary_type"  : "text_only",
            "confidence"    : 0.90,
            "routing_action": "extract_text_direct",
            "text_ratio"    : round(text_ratio, 3),
            "image_ratio"   : round(image_ratio, 3),
            "table_ratio"   : round(table_ratio, 3),
            "embedded_types": [],
            "notes": f"Digital text PDF — {pages_with_text}/{total_pages} pages have text",
        }
 
    # Rule 3 — table-heavy (FIX BUG-13: was Rule 2, now Rule 3)
    if table_ratio >= 0.5 and text_ratio >= 0.3:
        return {
            "primary_type"  : "table_heavy",
            "confidence"    : 0.80,
            "routing_action": "extract_tables_then_ocr",
            "text_ratio"    : round(text_ratio, 3),
            "image_ratio"   : round(image_ratio, 3),
            "table_ratio"   : round(table_ratio, 3),
            "embedded_types": [],
            "notes": f"Table-heavy PDF — {pages_with_tables}/{total_pages} pages have tables",
        }
 
    # Rule 4 — scanned / image-based
    if image_ratio >= 0.6 and text_ratio < 0.3:
        return {
            "primary_type"  : "image_based",
            "confidence"    : 0.85,
            "routing_action": "render_pages_then_ocr",
            "text_ratio"    : round(text_ratio, 3),
            "image_ratio"   : round(image_ratio, 3),
            "table_ratio"   : round(table_ratio, 3),
            "embedded_types": [],
            "notes": f"Scanned PDF — {pages_with_images}/{total_pages} pages are image-based",
        }
 
    # Rule 5 — mixed fallback
    return {
        "primary_type"  : "mixed",
        "confidence"    : 0.70,
        "routing_action": "render_pages_then_ocr",
        "text_ratio"    : round(text_ratio, 3),
        "image_ratio"   : round(image_ratio, 3),
        "table_ratio"   : round(table_ratio, 3),
        "embedded_types": [],
        "notes": "Mixed PDF — combination of text, images, and/or tables",
    }
 
 
# ── FIX BUG-14: _route_table_heavy() — lazy page rendering ───────────────
 
def _route_table_heavy(pdf_path: str, analysis: dict, classification: dict) -> dict:
    """Lazy-render only pages without extractable text (BUG-14)."""
    return _route_hybrid(
        pdf_path,
        analysis,
        classification,
        "extract_tables_then_ocr",
    )
 
 
# ── FIX BUG-11: extract_embedded_files() — remove Method 2 ──────────────
 
def extract_embedded_files(pdf_path: str, output_dir: str = None) -> list:
    """
    FIX BUG-11: Method 2 (XObject image extraction) REMOVED.
    Page images are NOT file attachments. Mixing them with actual embedded
    files (xlsx, docx, etc.) corrupts the embedded_files list and wastes
    memory extracting rendered pages as raw bytes.
    Page rendering is handled exclusively by extract_images_from_pdf().
    """
    pdf_path  = str(pdf_path)
    extracted = []
 
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
 
    try:
        with fitz.open(pdf_path) as fitz_doc:
            for i in range(fitz_doc.embfile_count()):
                info      = fitz_doc.embfile_info(i)
                file_name = info.get("filename", f"embedded_{i}")
                raw_bytes = fitz_doc.embfile_get(i)
                file_type = _detect_file_type_from_bytes(raw_bytes)
                entry = {
                    "source"    : "embedded_stream",
                    "index"     : i,
                    "file_name" : file_name,
                    "file_type" : file_type,
                    "size_bytes": len(raw_bytes),
                    "raw_bytes" : raw_bytes,
                    "saved_path": None,
                }
                if output_dir:
                    save_path = Path(output_dir) / file_name
                    save_path.write_bytes(raw_bytes)
                    entry["saved_path"] = str(save_path)
                extracted.append(entry)
    except Exception:
        pass
 
    return extracted

# Render one PDF page to a BGR numpy array at given DPI
def _render_page_to_bgr(fitz_page, dpi: int = 300) -> np.ndarray:
    zoom   = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix    = fitz_page.get_pixmap(matrix=matrix, alpha=False)
    img    = np.frombuffer(pix.samples, dtype=np.uint8)
    img    = img.reshape(pix.height, pix.width, pix.n)

    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif pix.n == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    return img


# Extract all page-level rendered images from PDF as BGR numpy arrays
def extract_images_from_pdf(pdf_path: str, dpi: int = 300) -> list:
    pdf_path = str(pdf_path)
    pages_out = []

    with fitz.open(pdf_path) as fitz_doc:
        for page_num in range(fitz_doc.page_count):
            fitz_page = fitz_doc[page_num]
            bgr = _render_page_to_bgr(fitz_page, dpi=dpi)
            pages_out.append({
                "page_num": page_num + 1,
                "image": bgr,
                "width": bgr.shape[1],
                "height": bgr.shape[0],
                "dpi": dpi,
            })

    return pages_out

# Extract all tables from all pages of a PDF using pdfplumber
def extract_tables_from_pdf(pdf_path: str) -> list:
    pdf_path   = str(pdf_path)
    all_tables = []

    with pdfplumber.open(pdf_path) as plumber_doc:
        for page_num, page in enumerate(plumber_doc.pages, 1):
            page_tables = _extract_page_tables(page)
            for tbl in page_tables:
                tbl["page_num"] = page_num
                all_tables.append(tbl)

    return all_tables


# Extract plain text from all pages of a PDF using pdfplumber
def extract_text_from_pdf(pdf_path: str) -> dict:
    pdf_path  = str(pdf_path)
    all_text  = {}

    with pdfplumber.open(pdf_path) as plumber_doc:
        for page_num, page in enumerate(plumber_doc.pages, 1):
            text = page.extract_text() or ""
            all_text[f"page_{page_num}"] = text.strip()

    return all_text

# Build routing result dict for text-only PDFs
def _route_text_only(pdf_path: str, analysis: dict, classification: dict) -> dict:
    text_data = extract_text_from_pdf(pdf_path)
    tables    = []
    for p in analysis["pages"]:
        tables.extend(p["tables"])

    return {
        "routing_action"    : "extract_text_direct",
        "primary_type"      : classification["primary_type"],
        "confidence"        : classification["confidence"],
        "extracted_text"    : text_data,
        "extracted_tables"  : tables,
        "rendered_images"   : [],
        "embedded_files"    : [],
        "notes"             : classification["notes"],
    }


def _route_hybrid(
        pdf_path: str,
        analysis: dict,
        classification: dict,
        routing_action: str) -> dict:
    """Extract native text/tables and lazily render only pages without text."""
    text_data = extract_text_from_pdf(pdf_path)
    tables = extract_tables_from_pdf(pdf_path)

    no_text_pages = {
        p["page_num"] for p in analysis["pages"] if not p["has_text"]
    }

    rendered = []
    if no_text_pages:
        with fitz.open(str(pdf_path)) as fitz_doc:
            for page_num in sorted(no_text_pages):
                fitz_page = fitz_doc[page_num - 1]
                bgr = _render_page_to_bgr(fitz_page, dpi=300)
                rendered.append({
                    "page_num": page_num,
                    "image": bgr,
                    "width": bgr.shape[1],
                    "height": bgr.shape[0],
                    "dpi": 300,
                })

    return {
        "routing_action": routing_action,
        "primary_type": classification["primary_type"],
        "confidence": classification["confidence"],
        "extracted_text": text_data,
        "extracted_tables": tables,
        "rendered_images": rendered,
        "embedded_files": [],
        "notes": classification["notes"],
    }


# Build routing result dict for scanned image-based PDFs (full render)
def _route_image_based(pdf_path: str, analysis: dict, classification: dict) -> dict:
    rendered = extract_images_from_pdf(pdf_path, dpi=300)
    tables   = []
    for p in analysis["pages"]:
        tables.extend(p["tables"])

    return {
        "routing_action"    : "render_pages_then_ocr",
        "primary_type"      : classification["primary_type"],
        "confidence"        : classification["confidence"],
        "extracted_text"    : {},
        "extracted_tables"  : tables,
        "rendered_images"   : rendered,
        "embedded_files"    : [],
        "notes"             : classification["notes"],
    }


# Build routing result dict for PDFs with embedded non-PDF files
def _route_embedded_files(
        pdf_path: str,
        analysis: dict,
        classification: dict,
        output_dir: str) -> dict:

    embedded = extract_embedded_files(pdf_path, output_dir=output_dir)
    rendered = extract_images_from_pdf(pdf_path, dpi=300)

    return {
        "routing_action"    : "extract_embedded_files",
        "primary_type"      : classification["primary_type"],
        "confidence"        : classification["confidence"],
        "extracted_text"    : {},
        "extracted_tables"  : [],
        "rendered_images"   : rendered,
        "embedded_files"    : embedded,
        "notes"             : classification["notes"],
    }


# Master function — analyze, classify, and extract in one call
def process_pdf_smart(pdf_path: str, output_dir: str = None) -> dict:
    pdf_path = str(pdf_path)

    # Step 1 — deep content analysis
    analysis = analyze_pdf_content(pdf_path)

    # Step 2 — classify PDF type and decide routing action
    classification = classify_pdf_type(analysis)

    routing_action = classification["routing_action"]

    # Step 3 — execute routing
    if routing_action == "extract_text_direct":
        result = _route_text_only(pdf_path, analysis, classification)

    elif routing_action == "render_pages_then_ocr":
        if classification.get("primary_type") == "mixed":
            result = _route_hybrid(
                pdf_path, analysis, classification, routing_action)
        else:
            result = _route_image_based(pdf_path, analysis, classification)

    elif routing_action == "extract_tables_then_ocr":
        result = _route_table_heavy(pdf_path, analysis, classification)

    elif routing_action == "extract_embedded_files":
        result = _route_embedded_files(
            pdf_path, analysis, classification, output_dir)

    else:
        # Fallback — render all pages
        result = _route_image_based(pdf_path, analysis, classification)

    # Step 4 — attach full analysis and metadata
    result["analysis"]      = analysis
    result["classification"] = classification
    result["pdf_path"]      = pdf_path
    result["processed_at"]  = datetime.now().isoformat()
    result["total_pages"]   = analysis["total_pages"]

    return result

# Return True if this PDF needs OCR (not pure digital text)
def pdf_needs_ocr(classification: dict) -> bool:
    return classification["routing_action"] in (
        "render_pages_then_ocr",
        "extract_tables_then_ocr",
    )


# Return True if PDF is scanned / image-based
def is_scanned_pdf(classification: dict) -> bool:
    return classification["primary_type"] == "image_based"


# Return True if PDF has extractable embedded non-image files
def has_embedded_non_image_files(analysis: dict) -> bool:
    return any(
        f["source"] == "embedded_stream"
        for f in analysis.get("embedded_files", [])
    )


# Return page images as list of BGR numpy arrays ready for preprocessing
def get_pages_for_preprocessing(result: dict) -> list:
    images = []
    for page in result.get("rendered_images", []):
        images.append(page["image"])
    return images


# Format a compact human-readable summary of analysis result
def summarize_pdf_result(result: dict) -> str:
    c   = result["classification"]
    a   = result["analysis"]
    sep = "─" * 55

    lines = [
        sep,
        f"  PDF ANALYSIS SUMMARY",
        sep,
        f"  File        : {Path(result['pdf_path']).name}",
        f"  Pages       : {a['total_pages']}",
        f"  Type        : {c['primary_type'].upper()}",
        f"  Confidence  : {c['confidence']*100:.1f}%",
        f"  Action      : {c['routing_action']}",
        f"  Text pages  : {a['pages_with_text']} / {a['total_pages']}",
        f"  Image pages : {a['pages_with_images']} / {a['total_pages']}",
        f"  Table pages : {a['pages_with_tables']} / {a['total_pages']}",
        f"  Embedded    : {len(a['embedded_files'])} file(s)",
        f"  Tables found: {len(a['all_tables'])}",
        f"  Notes       : {c['notes']}",
        sep,
    ]
    return "\n".join(lines)