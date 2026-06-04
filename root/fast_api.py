import sys
import uuid
import time
import json
import traceback
from pathlib import Path
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Body
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Pipeline modules ──
from root.data_loading import (
    load_file,
    ALLOWED_EXTENSIONS,
    UnsupportedFileTypeError,
    FileSizeExceededError,
    FileCorruptedError,
    EmptyFileError,
)
from root.pdf_analyzer  import (
    process_pdf_smart,
    summarize_pdf_result,
)
from root.preprocessing import run_preprocessing
from root import logger
from root.pipeline import (
    attach_handwriting,
    build_mapping_summary_fields,
    compute_ocr_stats,
    run_field_accuracy_evaluation,
    run_mapping_stage,
)
from root.field_accuracy import evaluate_fields
import importlib

UPLOAD_DIR    = Path("uploads")
OUTPUT_DIR    = Path("outputs")
RESULTS_DIR   = OUTPUT_DIR / "results"
MAPPED_DIR    = OUTPUT_DIR / "mapped"
LOG_DIR       = OUTPUT_DIR / "logs"
BOILERPLATE_PATH = PROJECT_ROOT / "boilerplate.json"
MAX_UPLOAD_MB = 20

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MAPPED_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(
    title       = "ESG OCR Pipeline API",
    description = "Document intake, PDF intelligence, and preprocessing microservice",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# In-memory job store — replace with Redis/DB in production
_job_store: dict = {}

# Save uploaded bytes to disk and return saved path
def _save_upload(file: UploadFile, job_id: str) -> Path:
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(file.filename or "upload").name
    dest    = job_dir / filename
    with open(dest, "wb") as f:
        f.write(file.file.read())
    return dest


# Validate extension before touching disk
def _check_extension(filename: str):
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code = 415,
            detail      = (
                f"Unsupported file type '{ext}'. "
                f"Allowed: {sorted(ALLOWED_EXTENSIONS)}"
            ),
        )


# Validate file size from UploadFile without saving
def _check_size(file: UploadFile):
    file.file.seek(0, 2)
    size_mb = file.file.tell() / (1024 * 1024)
    file.file.seek(0)
    if size_mb > MAX_UPLOAD_MB:
        raise HTTPException(
            status_code = 413,
            detail      = (
                f"File size {size_mb:.1f} MB exceeds "
                f"limit of {MAX_UPLOAD_MB} MB"
            ),
        )


# Build preprocessing summary dict from a single page result
def _page_summary(page: dict) -> dict:
    ana = page.get("analysis", {})
    dec = page.get("decision", {})
    ocr = page.get("ocr", {})
    handwriting = page.get("handwriting", {})
    return {
        "page_num": page.get("page_num"),
        "resolution": f"{ana.get('width',0)}x{ana.get('height',0)}",
        "blur_score": ana.get("blur_score"),
        "brightness": ana.get("brightness"),
        "contrast": ana.get("contrast"),
        "noise_level": ana.get("noise_level"),
        "skew_angle": ana.get("skew_angle"),
        "has_shadow": ana.get("shadow_detected") or ana.get("has_shadow"),
        "has_table": ana.get("has_table"),
        "is_blurry": ana.get("is_blurry"),
        "is_dark": ana.get("is_dark"),
        "is_skewed": ana.get("is_skewed"),
        "is_low_res": ana.get("is_low_res"),
        "steps_applied": page.get("steps_done"),
        "source_type": page.get("source_type"),
        "handwriting": {
            "label": handwriting.get("label") or ana.get("handwriting_label"),
            "confidence": handwriting.get("confidence") or ana.get("handwriting_conf"),
            "manual_review": (
                handwriting.get("manual_review")
                if "manual_review" in handwriting
                else ana.get("hw_manual_review")
            ),
            "review_reasons": handwriting.get("review_reasons", []),
        },
        "decision": dec,
        "ocr_text": ocr.get("text"),
        "ocr_model": ocr.get("model"),
        "ocr_confidence": ocr.get("confidence"),
        "ocr_quality_score": ocr.get("quality_score"),
        "ocr_warning": ocr.get("warning"),
        "ocr_error": ocr.get("error"),
    }


# Build PDF intelligence summary from pdf_analyzer result
def _pdf_intel_summary(pdf_result: dict) -> dict:
    c = pdf_result.get("classification", {})
    a = pdf_result.get("analysis", {})
    return {
        "primary_type"       : c.get("primary_type"),
        "routing_action"     : c.get("routing_action"),
        "confidence"         : c.get("confidence"),
        "text_ratio"         : c.get("text_ratio"),
        "image_ratio"        : c.get("image_ratio"),
        "table_ratio"        : c.get("table_ratio"),
        "total_pages"        : a.get("total_pages"),
        "pages_with_text"    : a.get("pages_with_text"),
        "pages_with_images"  : a.get("pages_with_images"),
        "pages_with_tables"  : a.get("pages_with_tables"),
        "tables_found"       : len(a.get("all_tables", [])),
        "embedded_files"     : len(a.get("embedded_files", [])),
        "has_embedded_files" : a.get("has_embedded_files"),
        "notes"              : c.get("notes", []),
    }


def _save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


# Run the full pipeline — load → pdf_analyze → preprocess
def _run_pipeline(saved_path: Path, job_id: str) -> dict:
    t0       = time.time()
    ext      = saved_path.suffix.lower()
    is_pdf   = ext == ".pdf"

    # ── Stage 1: Load ──
    loaded       = load_file(str(saved_path), use_pdf_intelligence=is_pdf)
    meta         = loaded["metadata"]
    pdf_intel    = loaded.get("pdf_intelligence")

    # ── Stage 2: Preprocess + OCR ──
    model = importlib.import_module('root.model')
    preprocessed = model.process_loaded_file(loaded)

    # ── Stage 3: Build response ──
    pages = attach_handwriting(preprocessed["pages"])
    pages_summary = [_page_summary(p) for p in pages]
    stats = compute_ocr_stats(pages)
    mapping_result = run_mapping_stage(
        pages=pages,
        pdf_intelligence=pdf_intel,
        output_path=MAPPED_DIR / f"{meta.get('file_stem') or saved_path.stem}_{job_id}_mapped.json",
        verbose=False,
    )
    doc_eval = mapping_result.get("accuracy") or {}
    elapsed = round(time.time() - t0, 3)

    mapping_fields = build_mapping_summary_fields(mapping_result)

    result = {
        "job_id"          : job_id,
        "processing_status" : "completed",
        "automation_status" : doc_eval.get("status", "unknown"),
        "status"          : "completed",
        "file_name"       : meta["file_name"],
        "file_type"       : meta["file_type"],
        "file_size_mb"    : meta["size_mb"],
        "page_count"      : preprocessed["page_count"],
        "processed_at"    : datetime.now().isoformat(),
        "elapsed_seconds" : elapsed,
        "ocr_summary"     : stats,
        "any_low_quality" : stats.get("any_low_quality", False),
        "accuracy"        : {
            "document_status": doc_eval.get("status"),
            "mapping_allowed": doc_eval.get("mapping_allowed"),
            "text_source"    : doc_eval.get("text_source"),
            "reasons"        : doc_eval.get("reasons", []),
        },
        "pages"           : pages_summary,
        "mapping"         : mapping_result,
        "pdf_intelligence": _pdf_intel_summary(pdf_intel) if pdf_intel else None,
        **mapping_fields,
    }

    result_path = RESULTS_DIR / f"{meta.get('file_stem', saved_path.stem)}_{job_id}_ocr.json"
    result["result_path"] = str(result_path)
    _save_json(result, result_path)

    logger.log_processing(
        job_id=job_id,
        file_name=meta.get("file_name", saved_path.name),
        file_type=meta.get("file_type", "unknown"),
        page_count=preprocessed["page_count"],
        ocr_model=stats.get("model_used") or "none",
        ocr_confidence=stats.get("avg_confidence") or 0.0,
        doc_type=meta.get("pdf_type", meta.get("file_type", "unknown")),
        routing_action=meta.get("pdf_routing_action", "direct_image_ocr"),
        elapsed_sec=elapsed,
        manual_review=any(
            (p.get("analysis") or {}).get("hw_manual_review")
            for p in pages
        ),
        review_reasons=[
            reason
            for p in pages
            for reason in (p.get("handwriting") or {}).get("review_reasons", [])
        ],
        extra={
            "result_path": str(result_path),
            "mapping_status": mapping_result.get("status"),
            "mapping_output_path": mapping_result.get("output_path"),
            "any_low_quality": stats.get("any_low_quality", False),
            "automation_status": doc_eval.get("status"),
            "gate_reasons": doc_eval.get("reasons", []),
            "text_source": doc_eval.get("text_source"),
            "mapping_skipped": mapping_result.get("status") == "skipped",
        },
    )

    return result


# Background task — runs pipeline and updates job store
def _background_pipeline(job_id: str, saved_path: Path):
    try:
        _job_store[job_id]["status"] = "processing"
        result                       = _run_pipeline(saved_path, job_id)
        _job_store[job_id].update(result)
        _job_store[job_id]["status"] = "completed"
    except Exception as e:
        _job_store[job_id]["status"] = "failed"
        _job_store[job_id]["error"]  = str(e)
        _job_store[job_id]["trace"]  = traceback.format_exc()
        logger.log_error(
            job_id=job_id,
            file_name=str(saved_path.name),
            error=e,
            stage="background_pipeline",
            trace=_job_store[job_id]["trace"],
        )


# Health check — returns service status
@app.get("/health", tags=["System"])
def health():
    return {
        "status"     : "ok",
        "service"    : "ESG OCR Pipeline",
        "version"    : "1.0.0",
        "timestamp"  : datetime.now().isoformat(),
        "allowed_ext": sorted(ALLOWED_EXTENSIONS),
        "max_size_mb": MAX_UPLOAD_MB,
        "boilerplate_available": BOILERPLATE_PATH.exists(),
        "mapping_output_dir": str(MAPPED_DIR),
    }


# Single file upload — synchronous — returns full pipeline result
@app.post("/upload/single", tags=["Pipeline"])
async def upload_single(file: UploadFile = File(...)):
    _check_extension(file.filename)
    _check_size(file)

    job_id     = str(uuid.uuid4())
    saved_path = _save_upload(file, job_id)

    try:
        result = _run_pipeline(saved_path, job_id)
    except (UnsupportedFileTypeError,
            FileSizeExceededError,
            FileCorruptedError,
            EmptyFileError) as e:
        logger.log_validation_error(
            job_id=job_id,
            file_name=file.filename or "upload",
            reason=str(e),
        )
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.log_error(
            job_id=job_id,
            file_name=file.filename or "upload",
            error=e,
            stage="upload_single",
        )
        raise HTTPException(
            status_code = 500,
            detail      = f"Pipeline error: {str(e)}"
        )

    _job_store[job_id] = result
    return JSONResponse(content=result)


# Single file upload — async — returns job_id immediately
@app.post("/upload/single/async", tags=["Pipeline"])
async def upload_single_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    _check_extension(file.filename)
    _check_size(file)

    job_id     = str(uuid.uuid4())
    saved_path = _save_upload(file, job_id)

    _job_store[job_id] = {
        "job_id"    : job_id,
        "status"    : "queued",
        "file_name" : file.filename,
        "queued_at" : datetime.now().isoformat(),
    }

    background_tasks.add_task(_background_pipeline, job_id, saved_path)

    return JSONResponse(
        status_code = 202,
        content     = {
            "job_id"    : job_id,
            "status"    : "queued",
            "poll_url"  : f"/status/{job_id}",
            "message"   : "Job queued. Poll /status/{job_id} for result.",
        }
    )


# Batch upload — multiple files, synchronous
@app.post("/upload/batch", tags=["Pipeline"])
async def upload_batch(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    if len(files) > 10:
        raise HTTPException(
            status_code = 400,
            detail      = "Batch limit is 10 files per request"
        )

    results = []
    for file in files:
        job_id = str(uuid.uuid4())
        try:
            _check_extension(file.filename)
            _check_size(file)
            saved_path = _save_upload(file, job_id)
            result     = _run_pipeline(saved_path, job_id)
            result["status"] = "completed"
        except HTTPException as e:
            logger.log_validation_error(
                job_id=job_id,
                file_name=file.filename or "upload",
                reason=str(e.detail),
            )
            result = {
                "job_id"   : job_id,
                "file_name": file.filename,
                "status"   : "failed",
                "error"    : e.detail,
            }
        except Exception as e:
            logger.log_error(
                job_id=job_id,
                file_name=file.filename or "upload",
                error=e,
                stage="upload_batch",
            )
            result = {
                "job_id"   : job_id,
                "file_name": file.filename,
                "status"   : "failed",
                "error"    : str(e),
            }

        _job_store[job_id] = result
        results.append(result)

    total    = len(results)
    success  = sum(1 for r in results if r.get("status") == "completed")
    failed   = total - success

    return JSONResponse(content={
        "batch_summary": {
            "total"  : total,
            "success": success,
            "failed" : failed,
        },
        "results": results,
    })


# Poll job status for async uploads
@app.get("/status/{job_id}", tags=["Pipeline"])
def get_status(job_id: str):
    if job_id not in _job_store:
        raise HTTPException(
            status_code = 404,
            detail      = f"Job '{job_id}' not found"
        )
    return JSONResponse(content=_job_store[job_id])


# PDF intelligence only — no OCR, returns routing decision
@app.post("/analyze/pdf", tags=["Analysis"])
async def analyze_pdf(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext != ".pdf":
        raise HTTPException(
            status_code = 415,
            detail      = "This endpoint only accepts PDF files"
        )
    _check_size(file)

    job_id     = str(uuid.uuid4())
    saved_path = _save_upload(file, job_id)

    try:
        t0 = time.time()
        pdf_result = process_pdf_smart(str(saved_path))
        intel      = _pdf_intel_summary(pdf_result)
        summary    = summarize_pdf_result(pdf_result)

        # Include per-page breakdown
        pages_detail = []
        for p in pdf_result["analysis"]["pages"]:
            pages_detail.append({
                "page_num"   : p["page_num"],
                "text_chars" : p["text_chars"],
                "image_count": p["image_count"],
                "has_text"   : p["has_text"],
                "has_images" : p["has_images"],
                "has_tables" : p["has_tables"],
                "table_count": len(p["tables"]),
            })

        logger.log_pdf_analysis(
            job_id=job_id,
            file_name=file.filename or saved_path.name,
            pdf_type=intel.get("primary_type") or "unknown",
            routing_action=intel.get("routing_action") or "unknown",
            confidence=intel.get("confidence") or 0.0,
            total_pages=intel.get("total_pages") or 0,
            tables_found=intel.get("tables_found") or 0,
            embedded_files=intel.get("embedded_files") or 0,
            elapsed_sec=time.time() - t0,
        )

        return JSONResponse(content={
            "job_id"         : job_id,
            "file_name"      : file.filename,
            "pdf_intelligence": intel,
            "pages_detail"   : pages_detail,
            "text_summary"   : summary,
            "analyzed_at"    : datetime.now().isoformat(),
        })

    except Exception as e:
        logger.log_error(
            job_id=job_id,
            file_name=file.filename or "upload",
            error=e,
            stage="analyze_pdf",
        )
        raise HTTPException(
            status_code = 500,
            detail      = f"PDF analysis error: {str(e)}"
        )


# Preprocessing preview — returns metrics only, no OCR
@app.post("/preprocess/preview", tags=["Analysis"])
async def preprocess_preview(file: UploadFile = File(...)):
    _check_extension(file.filename)
    _check_size(file)

    job_id     = str(uuid.uuid4())
    saved_path = _save_upload(file, job_id)

    try:
        t0 = time.time()
        loaded       = load_file(
            str(saved_path),
            use_pdf_intelligence=saved_path.suffix.lower() == ".pdf"
        )
        preprocessed = run_preprocessing(loaded)
        pages        = [_page_summary(p) for p in preprocessed["pages"]]
        logger.log_preprocessing_event(
            job_id=job_id,
            file_name=file.filename or saved_path.name,
            file_type=loaded["metadata"].get("file_type", "unknown"),
            page_count=preprocessed["page_count"],
            pages_meta=pages,
            elapsed_sec=time.time() - t0,
        )

        return JSONResponse(content={
            "job_id"      : job_id,
            "file_name"   : file.filename,
            "file_type"   : loaded["metadata"]["file_type"],
            "page_count"  : preprocessed["page_count"],
            "pages"       : pages,
            "previewed_at": datetime.now().isoformat(),
        })

    except Exception as e:
        logger.log_error(
            job_id=job_id,
            file_name=file.filename or "upload",
            error=e,
            stage="preprocess_preview",
        )
        raise HTTPException(
            status_code = 500,
            detail      = f"Preprocessing error: {str(e)}"
        )


@app.post("/evaluate/field-accuracy", tags=["Evaluation"])
async def evaluate_field_accuracy(
    ground_truth: dict = Body(..., embed=True),
    predicted: dict = Body(..., embed=True),
):
    """
    Compare predicted mapped JSON to ground truth using the weighted
    Levenshtein field accuracy formula from the OCR accuracy specification.
    """
    try:
        result = evaluate_fields(ground_truth, predicted)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Field accuracy evaluation error: {str(e)}",
        )


@app.post("/evaluate/field-accuracy/files", tags=["Evaluation"])
async def evaluate_field_accuracy_files(
    ground_truth: UploadFile = File(...),
    predicted: UploadFile = File(...),
):
    """Evaluate accuracy from two uploaded JSON files (ground truth + predicted)."""
    job_id = str(uuid.uuid4())
    try:
        gt_dir = UPLOAD_DIR / job_id
        gt_dir.mkdir(parents=True, exist_ok=True)
        gt_path = gt_dir / Path(ground_truth.filename or "ground_truth.json").name
        pred_path = gt_dir / Path(predicted.filename or "predicted.json").name

        gt_path.write_bytes(await ground_truth.read())
        pred_path.write_bytes(await predicted.read())

        result = run_field_accuracy_evaluation(gt_path, pred_path)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Field accuracy evaluation error: {str(e)}",
        )


# List all jobs in memory — useful for debugging
@app.get("/jobs", tags=["System"])
def list_jobs():
    summary = []
    for jid, data in _job_store.items():
        summary.append({
            "job_id"    : jid,
            "status"    : data.get("status"),
            "file_name" : data.get("file_name"),
            "processed_at": data.get("processed_at"),
        })
    return JSONResponse(content={
        "total_jobs": len(summary),
        "jobs"      : summary,
    })

if __name__ == "__main__":
    uvicorn.run(
        "root.fast_api:app",
        host     = "0.0.0.0",
        port     = 8001,
        reload   = True,
        log_level= "info",
    )
