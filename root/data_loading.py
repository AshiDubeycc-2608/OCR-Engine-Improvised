import os
import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
import fitz
from datetime import datetime

# pdf_analyzer imported here — used for smart PDF routing
from .pdf_analyzer import (
    process_pdf_smart,
    pdf_needs_ocr,
    is_scanned_pdf,
)


ALLOWED_EXTENSIONS = {'.jpeg', '.jpg', '.png', '.pdf'}
MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


class UnsupportedFileTypeError(Exception):
    pass

class FileSizeExceededError(Exception):
    pass

class FileCorruptedError(Exception):
    pass

class EmptyFileError(Exception):
    pass


# Validate file — extension, size, existence, emptiness
def validate_file(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type: {extension}. "
            f"Allowed: {ALLOWED_EXTENSIONS}")

    file_size = os.path.getsize(file_path)
    if file_size == 0:
        raise EmptyFileError(f"File is empty: {file_path}")

    if file_size > MAX_FILE_SIZE_BYTES:
        raise FileSizeExceededError(
            f"File size {file_size / (1024*1024):.2f}MB "
            f"exceeds limit of {MAX_FILE_SIZE_MB}MB")

    return True


# Get file metadata — name, size, path, timestamps
def get_file_metadata(file_path):
    file_path = Path(file_path)
    stat      = os.stat(file_path)

    return {
        "file_name"      : file_path.name,
        "file_stem"      : file_path.stem,
        "extension"      : file_path.suffix.lower(),
        "size_bytes"     : stat.st_size,
        "size_mb"        : round(stat.st_size / (1024*1024), 3),
        "absolute_path"  : str(file_path.resolve()),
        "uploaded_at"    : datetime.now().isoformat()
    }


# Load JPEG or JPG with EXIF orientation applied
def load_jpeg_jpg(file_path):
    pil_image = Image.open(str(file_path))
    pil_image = ImageOps.exif_transpose(pil_image)

    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    if image is None or image.size == 0:
        raise FileCorruptedError(f"Could not read image: {file_path}")

    return [image]


# Load PNG image with RGBA transparency and EXIF orientation handling
def load_png(file_path):
    pil_image = Image.open(str(file_path))
    pil_image = ImageOps.exif_transpose(pil_image)

    if pil_image.mode == 'RGBA':
        background = Image.new(
            'RGBA', pil_image.size, (255, 255, 255))
        background.paste(pil_image, mask=pil_image.split()[3])
        pil_image = background.convert('RGB')

    elif pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')

    image = cv2.cvtColor(
        np.array(pil_image), cv2.COLOR_RGB2BGR)

    return [image]


# Route image loading by extension
def load_image(file_path):
    extension = Path(file_path).suffix.lower()
    if extension in ('.jpeg', '.jpg'):
        return load_jpeg_jpg(file_path)
    if extension == '.png':
        return load_png(file_path)
    raise UnsupportedFileTypeError(
        f"Unsupported image extension: {extension}")


# Load PDF using PyMuPDF — render each page at 3x scale to BGR array
def load_pdf(file_path):
    pages = []
    with fitz.open(str(file_path)) as doc:
        if doc.page_count == 0:
            raise EmptyFileError(
                f"PDF has no pages: {file_path}")

        for page_num in range(doc.page_count):
            page = doc[page_num]
            matrix = fitz.Matrix(3.0, 3.0)
            pix = page.get_pixmap(matrix=matrix)
            img = np.frombuffer(pix.samples, dtype=np.uint8)
            img = img.reshape(pix.height, pix.width, pix.n)

            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif pix.n == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                raise FileCorruptedError(
                    f"Unsupported PDF pixel format ({pix.n} channels): {file_path}")

            pages.append(img)

    return pages


def _build_native_text_by_page(pdf_result):
    """Map pdfplumber page keys (page_1, page_2, ...) to 1-based page numbers."""
    extracted = pdf_result.get("extracted_text") or {}
    native = {}
    for key, text in extracted.items():
        if not key.startswith("page_"):
            continue
        try:
            page_num = int(key.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        native[page_num] = (text or "").strip()
    return native


def _build_page_images_by_num(pdf_result):
    """Map rendered PDF pages to 1-based page numbers."""
    page_images = {}
    for page in pdf_result.get("rendered_images", []):
        page_num = page.get("page_num")
        image = page.get("image")
        if page_num is not None and image is not None:
            page_images[int(page_num)] = image
    return page_images


# ── CHANGED: Load PDF with full intelligence routing via pdf_analyzer ──
# Returns standard images list + attaches pdf_intelligence metadata
def load_pdf_smart(file_path, output_dir=None):
    pdf_result = process_pdf_smart(str(file_path), output_dir=output_dir)
    routing = pdf_result.get("classification", {}).get("routing_action", "")
    native_text_by_page = _build_native_text_by_page(pdf_result)
    page_images_by_num = _build_page_images_by_num(pdf_result)
    images = list(page_images_by_num.values())

    # Do not re-render when native text or targeted renders already cover the document.
    if not images and routing == "extract_text_direct":
        pass
    elif not images and native_text_by_page:
        pass
    elif not images:
        images = load_pdf(file_path)
        page_images_by_num = {
            page_num: image
            for page_num, image in enumerate(images, start=1)
        }

    return images, pdf_result, native_text_by_page, page_images_by_num


# Master file loader — routes by extension and attaches metadata
def load_file(file_path, use_pdf_intelligence=True, output_dir=None):
    file_path = Path(file_path)
    validate_file(file_path)

    metadata  = get_file_metadata(file_path)
    extension = metadata["extension"]

    pdf_intelligence = None
    native_text_by_page = {}
    page_images_by_num = {}

    if extension in ('.jpeg', '.jpg', '.png'):
        images    = load_image(file_path)
        file_type = "image"
        raw_data  = None
        page_images_by_num = {
            page_num: image
            for page_num, image in enumerate(images, start=1)
        }

    elif extension == '.pdf':
        if use_pdf_intelligence:
            # ── CHANGED: smart routing through pdf_analyzer ──
            images, pdf_intelligence, native_text_by_page, page_images_by_num = load_pdf_smart(
                file_path, output_dir=output_dir)
        else:
            images = load_pdf(file_path)
            page_images_by_num = {
                page_num: image
                for page_num, image in enumerate(images, start=1)
            }

        file_type = "pdf"
        raw_data  = None

    else:
        raise UnsupportedFileTypeError(
            f"Unsupported file type: {extension}. "
            f"Allowed: {ALLOWED_EXTENSIONS}")

    if pdf_intelligence is not None:
        page_count = pdf_intelligence.get("analysis", {}).get(
            "total_pages", len(images) or len(native_text_by_page)
        )
    else:
        page_count = len(page_images_by_num) or len(images)

    metadata.update({
        "file_type"  : file_type,
        "page_count" : page_count,
    })

    # ── CHANGED: attach pdf_intelligence to output dict ──
    if pdf_intelligence is not None:
        metadata["pdf_type"]              = pdf_intelligence["classification"]["primary_type"]
        metadata["pdf_routing_action"]    = pdf_intelligence["classification"]["routing_action"]
        metadata["pdf_needs_ocr"]         = pdf_needs_ocr(pdf_intelligence["classification"])
        metadata["pdf_is_scanned"]        = is_scanned_pdf(pdf_intelligence["classification"])
        metadata["pdf_has_embedded"]      = pdf_intelligence["analysis"]["has_embedded_files"]
        metadata["pdf_tables_found"]      = len(pdf_intelligence["analysis"]["all_tables"])

    return {
        "images"              : images,
        "metadata"            : metadata,
        "raw_data"            : None,
        "pdf_intelligence"    : pdf_intelligence,
        "native_text_by_page" : native_text_by_page,
        "page_images_by_num"  : page_images_by_num,
    }


# Batch load multiple files — collects errors without stopping
def load_multiple_files(file_paths, use_pdf_intelligence=True, output_dir=None):
    results = []

    for file_path in file_paths:
        try:
            result          = load_file(
                file_path,
                use_pdf_intelligence=use_pdf_intelligence,
                output_dir=output_dir)
            result["status"] = "success"
            result["error"]  = None
            results.append(result)

        except (UnsupportedFileTypeError,
                FileSizeExceededError,
                FileCorruptedError,
                EmptyFileError,
                FileNotFoundError) as e:
            results.append({
                "images"          : [],
                "metadata"        : get_file_metadata(file_path)
                                    if Path(file_path).exists()
                                    else {"file_name": str(file_path)},
                "raw_data"        : None,
                "pdf_intelligence": None,
                "status"          : "failed",
                "error"           : str(e)
            })

    return results


# Quick format check — returns True if extension is supported
def is_supported(file_path):
    return Path(file_path).suffix.lower() in ALLOWED_EXTENSIONS


# Return broad file category — image / pdf / unknown
def get_file_type(file_path):
    ext = Path(file_path).suffix.lower()
    if ext in ('.jpeg', '.jpg', '.png'):
        return "image"
    elif ext == '.pdf':
        return "pdf"
    return "unknown"