import json
import traceback
import threading
from pathlib import Path
from datetime import datetime

LOG_DIR            = Path("outputs") / "logs"
PROCESSING_LOG     = LOG_DIR / "processing_log.json"
ERROR_LOG          = LOG_DIR / "error_log.json"

LOG_DIR.mkdir(parents=True, exist_ok=True)

# Thread lock — prevents concurrent writes from corrupting JSON
_write_lock = threading.Lock()


# Read existing log file — returns list; empty list if missing or corrupt
def _read_log(log_path: Path) -> list:
    if not log_path.exists():
        return []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        # File corrupt or unreadable — start fresh, keep old as backup
        _backup_corrupt(log_path)
        return []


# Write list back to log file atomically via temp file
def _write_log(log_path: Path, entries: list):
    tmp = log_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False, default=str)
    tmp.replace(log_path)


# Rename corrupt log file so it is not lost — adds timestamp suffix
def _backup_corrupt(log_path: Path):
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup  = log_path.with_name(f"{log_path.stem}_corrupt_{ts}.json")
    try:
        log_path.rename(backup)
    except OSError:
        pass


# Append one entry to a log file — thread-safe
def _append_entry(log_path: Path, entry: dict):
    with _write_lock:
        entries = _read_log(log_path)
        entries.append(entry)
        _write_log(log_path, entries)


# Log a successfully processed document — called after full pipeline
def log_processing(
    job_id      : str,
    file_name   : str,
    file_type   : str,
    page_count  : int,
    ocr_model   : str,
    ocr_confidence : float,
    doc_type    : str,
    routing_action : str,
    elapsed_sec : float,
    manual_review  : bool = False,
    review_reasons : list = None,
    extra       : dict = None,
):
    entry = {
        "job_id"           : job_id,
        "file_name"        : file_name,
        "file_type"        : file_type,
        "page_count"       : page_count,
        "document_type"    : doc_type,
        "ocr_model_used"   : ocr_model,
        "ocr_confidence"   : round(ocr_confidence, 4),
        "routing_action"   : routing_action,
        "elapsed_seconds"  : round(elapsed_sec, 3),
        "manual_review"    : manual_review,
        "review_reasons"   : review_reasons or [],
        "processed_at"     : datetime.now().isoformat(),
        "extra"            : extra or {},
    }
    _append_entry(PROCESSING_LOG, entry)


# Log a preprocessing-only event (no OCR yet — portal preview stage)
def log_preprocessing_event(
    job_id     : str,
    file_name  : str,
    file_type  : str,
    page_count : int,
    pages_meta : list,
    elapsed_sec: float,
):
    entry = {
        "job_id"          : job_id,
        "file_name"       : file_name,
        "file_type"       : file_type,
        "page_count"      : page_count,
        "pages_meta"      : pages_meta,
        "elapsed_seconds" : round(elapsed_sec, 3),
        "event"           : "preprocessing_only",
        "processed_at"    : datetime.now().isoformat(),
    }
    _append_entry(PROCESSING_LOG, entry)


# Log a PDF intelligence analysis event
def log_pdf_analysis(
    job_id         : str,
    file_name      : str,
    pdf_type       : str,
    routing_action : str,
    confidence     : float,
    total_pages    : int,
    tables_found   : int,
    embedded_files : int,
    elapsed_sec    : float,
):
    entry = {
        "job_id"          : job_id,
        "file_name"       : file_name,
        "pdf_type"        : pdf_type,
        "routing_action"  : routing_action,
        "confidence"      : round(confidence, 4),
        "total_pages"     : total_pages,
        "tables_found"    : tables_found,
        "embedded_files"  : embedded_files,
        "elapsed_seconds" : round(elapsed_sec, 3),
        "event"           : "pdf_analysis",
        "processed_at"    : datetime.now().isoformat(),
    }
    _append_entry(PROCESSING_LOG, entry)


# Log a pipeline error — called in except blocks
def log_error(
    job_id    : str,
    file_name : str,
    error     : Exception,
    stage     : str,
    trace     : str = None,
    extra     : dict = None,
):
    entry = {
        "job_id"      : job_id,
        "file_name"   : file_name,
        "stage"       : stage,
        "error_type"  : type(error).__name__,
        "error_msg"   : str(error),
        "traceback"   : trace or traceback.format_exc(),
        "extra"       : extra or {},
        "logged_at"   : datetime.now().isoformat(),
    }
    _append_entry(ERROR_LOG, entry)


# Log a validation error — file rejected before pipeline starts
def log_validation_error(
    job_id    : str,
    file_name : str,
    reason    : str,
):
    entry = {
        "job_id"    : job_id,
        "file_name" : file_name,
        "stage"     : "validation",
        "error_type": "ValidationError",
        "error_msg" : reason,
        "traceback" : None,
        "extra"     : {},
        "logged_at" : datetime.now().isoformat(),
    }
    _append_entry(ERROR_LOG, entry)

# Return full processing log as list
def get_processing_log() -> list:
    return _read_log(PROCESSING_LOG)


# Return full error log as list
def get_error_log() -> list:
    return _read_log(ERROR_LOG)


# Return last N entries from processing log
def get_recent_processing(n: int = 20) -> list:
    entries = _read_log(PROCESSING_LOG)
    return entries[-n:]


# Return last N entries from error log
def get_recent_errors(n: int = 20) -> list:
    entries = _read_log(ERROR_LOG)
    return entries[-n:]


# Return all log entries for a specific job_id
def get_job_logs(job_id: str) -> dict:
    proc   = [e for e in _read_log(PROCESSING_LOG) if e.get("job_id") == job_id]
    errors = [e for e in _read_log(ERROR_LOG)      if e.get("job_id") == job_id]
    return {"processing": proc, "errors": errors}


# Return summary stats from processing log
def get_log_stats() -> dict:
    proc   = _read_log(PROCESSING_LOG)
    errors = _read_log(ERROR_LOG)

    doc_types = {}
    ocr_models = {}
    total_elapsed = 0.0
    manual_review_count = 0

    for e in proc:
        dt = e.get("document_type", "unknown")
        doc_types[dt] = doc_types.get(dt, 0) + 1

        m = e.get("ocr_model_used", "unknown")
        ocr_models[m] = ocr_models.get(m, 0) + 1

        total_elapsed += e.get("elapsed_seconds", 0)
        if e.get("manual_review"):
            manual_review_count += 1

    avg_elapsed = (total_elapsed / len(proc)) if proc else 0.0

    return {
        "total_processed"    : len(proc),
        "total_errors"       : len(errors),
        "manual_review_count": manual_review_count,
        "avg_elapsed_seconds": round(avg_elapsed, 3),
        "by_document_type"   : doc_types,
        "by_ocr_model"       : ocr_models,
        "log_path_processing": str(PROCESSING_LOG),
        "log_path_errors"    : str(ERROR_LOG),
    }

# Clear processing log — use only in dev/testing
def clear_processing_log():
    _write_log(PROCESSING_LOG, [])


# Clear error log — use only in dev/testing
def clear_error_log():
    _write_log(ERROR_LOG, [])