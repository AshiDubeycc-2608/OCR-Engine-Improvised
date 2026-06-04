"""CLI and API pipeline orchestration for the industrial OCR workflow."""

import gc
import importlib
import json
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from root import logger
from root.accuracy import evaluate_document
from root.field_accuracy import evaluate_fields, evaluate_from_files
from root.data_loading import get_file_type, load_file
from root.debug_panel import (
    build_debug_panel,
    print_handwriting_analysis,
    print_quality_analysis,
    save_preview,
)
from root.handwriting_detector import detect_handwriting
from root.mapping import MappingError, run_mapping_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOILERPLATE_PATH = PROJECT_ROOT / "boilerplate.json"
MAPPED_DIR = PROJECT_ROOT / "outputs" / "mapped"


def attach_handwriting(pages: list[dict]) -> list[dict]:
    """Ensure each page has handwriting analysis attached."""
    for page in pages:
        if page.get("handwriting"):
            continue

        preprocessing = page.get("preprocessing") or {}
        enhanced_gray = preprocessing.get("enhanced_gray")
        if enhanced_gray is None or enhanced_gray.size <= 1:
            continue

        handwriting = detect_handwriting(enhanced_gray)
        analysis = page.setdefault("analysis", {})

        page["handwriting"] = handwriting
        analysis["is_handwritten"] = handwriting.get("label") == "handwritten"
        analysis["handwriting_label"] = handwriting.get("label")
        analysis["handwriting_conf"] = handwriting.get("confidence")
        analysis["hw_manual_review"] = handwriting.get("manual_review", False)

    return pages


def _format_table_block(table: dict) -> str:
    lines = [f"TABLE (page {table.get('page_num', '?')}):"]
    headers = table.get("headers") or []
    if headers:
        lines.append(" | ".join(str(h) for h in headers))
    for row in table.get("rows") or []:
        lines.append(" | ".join(str(c) for c in row))
    return "\n".join(lines)


def collect_document_text(pages: list[dict], pdf_intelligence: dict | None = None) -> str:
    """Collect per-page OCR text, merge native PDF text, and append tables."""
    pdf_intel = pdf_intelligence or {}
    extracted_text = pdf_intel.get("extracted_text") or {}
    chunks = []

    for page in pages:
        page_num = page.get("page_num")
        ocr_text = ((page.get("ocr") or {}).get("text") or "").strip()

        if not ocr_text and page_num is not None:
            native_key = f"page_{page_num}"
            ocr_text = (extracted_text.get(native_key) or "").strip()
            if ocr_text:
                chunks.append(f"PAGE {page_num} (native):\n{ocr_text}")
                continue

        if ocr_text:
            chunks.append(f"PAGE {page_num}:\n{ocr_text}")

    for table in pdf_intel.get("extracted_tables") or []:
        block = _format_table_block(table).strip()
        if block:
            chunks.append(block)

    return "\n\n".join(chunks)


def build_mapping_summary_fields(mapping_result: dict) -> dict:
    """Fields to embed mapped JSON in the final results output."""
    mapped_data = mapping_result.get("data")
    fields = {
        "mapping_status": mapping_result.get("status"),
        "mapped_output_path": mapping_result.get("output_path"),
        "mapping_reason": mapping_result.get("reason"),
        "mapped_data": mapped_data,
        "records": (mapped_data or {}).get("records") if mapped_data else None,
    }
    if mapping_result.get("status") == "skipped":
        fields["mapping_review_reasons"] = mapping_result.get("review_reasons", [])
    return fields


def compute_ocr_stats(pages: list[dict]) -> dict:
    confs = []
    models = []
    any_low_quality = False

    for page in pages:
        ocr = page.get("ocr") or {}
        if ocr.get("warning") == "low-quality":
            any_low_quality = True
        if ocr.get("confidence") is not None:
            try:
                confs.append(float(ocr.get("confidence") or 0.0))
            except (TypeError, ValueError):
                pass
        if ocr.get("model"):
            models.append(ocr["model"])

    return {
        "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
        "model_used": Counter(models).most_common(1)[0][0] if models else None,
        "any_low_quality": any_low_quality,
    }


def run_mapping_stage(
    pages: list[dict],
    pdf_intelligence: dict | None,
    output_path: Path,
    *,
    verbose: bool = True,
) -> dict:
    """Run accuracy gate and optional Gemini mapping."""
    extracted_text = collect_document_text(pages, pdf_intelligence)

    if not extracted_text.strip():
        return {
            "status": "skipped",
            "reason": "No OCR text available for mapping",
            "output_path": None,
            "data": None,
            "accuracy": evaluate_document(pages, pdf_intelligence),
        }

    if not BOILERPLATE_PATH.exists():
        return {
            "status": "skipped",
            "reason": f"Boilerplate file not found: {BOILERPLATE_PATH}",
            "output_path": None,
            "data": None,
            "accuracy": evaluate_document(pages, pdf_intelligence),
        }

    doc_eval = evaluate_document(pages, pdf_intelligence)
    if not doc_eval["mapping_allowed"]:
        if verbose:
            print(
                f"[INFO] Mapping skipped — quality gate: {doc_eval['reasons']}"
            )
        return {
            "status": "skipped",
            "reason": "quality_gate",
            "review_reasons": doc_eval["reasons"],
            "output_path": None,
            "data": None,
            "accuracy": doc_eval,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        mapped = run_mapping_pipeline(
            extracted_text=extracted_text,
            boilerplate_json_path=str(BOILERPLATE_PATH),
            output_json_path=str(output_path),
        )
    except MappingError as exc:
        if verbose:
            print(f"[ERROR] Mapping failed : {exc}")
        return {
            "status": "failed",
            "reason": str(exc),
            "output_path": str(output_path),
            "data": None,
            "accuracy": doc_eval,
        }
    except Exception as exc:
        if verbose:
            print(f"[ERROR] Mapping failed : {exc}")
        return {
            "status": "failed",
            "reason": str(exc),
            "output_path": str(output_path),
            "data": None,
            "accuracy": doc_eval,
        }

    if verbose:
        print(f"[INFO] Mapped output saved : {output_path}")

    return {
        "status": "completed",
        "reason": None,
        "output_path": str(output_path),
        "data": mapped,
        "accuracy": doc_eval,
    }


def run_field_accuracy_evaluation(
    ground_truth_path: str | Path,
    predicted_path: str | Path,
    *,
    weights_path: str | Path | None = None,
) -> dict:
    """Compare predicted mapped JSON to ground truth using the field accuracy formula."""
    return evaluate_from_files(
        ground_truth_path,
        predicted_path,
        weights_path=weights_path,
    )


def run_pipeline(file_path, save_output=True, ground_truth_path: str | Path | None = None):
    start_time = time.time()
    fp = Path(file_path)

    if not fp.exists():
        print(f"\n[ERROR] File not found : {fp}")
        sys.exit(1)

    print(f"\n{'=' * 75}")
    print("INDUSTRIAL OCR PIPELINE")
    print(f"{'=' * 75}")

    print(f"\n[1/5] FILE VALIDATION")
    print(f"File : {fp.name}")
    print(f"Type : {get_file_type(fp)}")
    print(f"Size : {fp.stat().st_size / 1024:.1f} KB")

    print(f"\n[2/5] DOCUMENT LOADING")
    loaded = load_file(str(fp), use_pdf_intelligence=True)
    metadata = loaded["metadata"]
    pdf_intelligence = loaded.get("pdf_intelligence")

    print(f"Pages Loaded : {metadata['page_count']}")
    if metadata.get("pdf_type"):
        print(f"PDF Type : {metadata['pdf_type']}")
        print(f"Routing : {metadata['pdf_routing_action']}")

    print(f"\n[3/5] PAGE PROCESSING")
    model = importlib.import_module("root.model")
    preprocessed = model.process_loaded_file(loaded)
    pages = preprocessed["pages"]
    all_results = []

    for page in pages:
        idx = page["page_num"]
        preprocess_result = page["preprocessing"]
        ocr_result = page["ocr"]

        print(f"\n{'#' * 75}")
        print(f"PROCESSING PAGE {idx}")
        print(f"{'#' * 75}")

        page_start = time.time()

        print("\n[STEP A] PREPROCESS + OCR")
        print("\nOCR RESULT")
        print(f"Model             : {ocr_result.get('model') or 'none'}")
        print(f"Source            : {ocr_result.get('source') or 'ocr'}")
        print(f"Confidence        : {ocr_result.get('confidence', 0.0)}")
        if ocr_result.get("warning"):
            print(f"Warning           : {ocr_result.get('warning')}")
        if ocr_result.get("error"):
            print(f"Error             : {ocr_result.get('error')}")
        print(f"Text              : {ocr_result.get('text') or ''}")

        print("\n[STEP B] HANDWRITING DETECTION")
        handwriting_result = None
        enhanced_gray = preprocess_result.get("enhanced_gray")
        if enhanced_gray is not None and enhanced_gray.size > 1:
            handwriting_result = detect_handwriting(enhanced_gray)
            print_quality_analysis(preprocess_result["metrics"], idx)
            print_handwriting_analysis(handwriting_result)
        else:
            print("[INFO] Skipping handwriting detection for native-text page")

        print("\n[STEP C] BUILDING DEBUG PANEL")
        save_path = None
        if enhanced_gray is not None and enhanced_gray.size > 1:
            panel = build_debug_panel(
                original=preprocess_result["original_gray"],
                enhanced=preprocess_result["enhanced_gray"],
                binary=preprocess_result["binary"],
                final=preprocess_result["final"],
                page_num=idx,
                label=(handwriting_result or {}).get("label", "unknown"),
                confidence=float((handwriting_result or {}).get("confidence", 0.0)),
            )

            if save_output:
                save_path = save_preview(panel, fp.stem, idx)
                print(f"[INFO] Preview Saved : {save_path}")

            del panel
        else:
            print("[INFO] Skipping debug panel for native-text page")

        processing_time = time.time() - page_start
        print(f"[INFO] Processing Time : {processing_time:.2f} sec")

        all_results.append({
            "page_num": idx,
            "preprocessing": preprocess_result,
            "handwriting": handwriting_result,
            "ocr": ocr_result,
            "analysis": page.get("analysis"),
            "preview_path": save_path,
            "processing_time": processing_time,
        })

        gc.collect()

    all_results = attach_handwriting(all_results)

    print(f"\n[4/5] STRUCTURED MAPPING")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mapped_output_path = MAPPED_DIR / f"{fp.stem}_{timestamp}_mapped.json"
    mapping_result = run_mapping_stage(
        pages=all_results,
        pdf_intelligence=pdf_intelligence,
        output_path=mapped_output_path,
        verbose=True,
    )
    mapping_status = mapping_result["status"]
    mapped_output_path = (
        Path(mapping_result["output_path"])
        if mapping_result.get("output_path")
        else None
    )
    doc_eval = mapping_result.get("accuracy") or evaluate_document(
        all_results, pdf_intelligence
    )
    ocr_stats = compute_ocr_stats(all_results)

    print(f"\n[5/5] SUMMARY")
    total_time = time.time() - start_time

    print(f"\n{'=' * 75}")
    print("PIPELINE FINISHED")
    print(f"{'=' * 75}")
    print(f"\nPages Processed : {len(all_results)}")
    print(f"Total Time      : {total_time:.2f} sec")
    print(f"Automation      : {doc_eval.get('status')}")
    if save_output:
        print("Preview Folder  : outputs/previews/")
    print()

    out_dir = PROJECT_ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fp.stem}_ocr_{timestamp}.json"

    pages_out = []
    for p in all_results:
        o = p.get("ocr") or {}
        pages_out.append({
            "page_num": p.get("page_num"),
            "text": o.get("text"),
            "confidence": o.get("confidence"),
            "model": o.get("model"),
            "warning": o.get("warning"),
            "error": o.get("error"),
        })

    mapping_fields = build_mapping_summary_fields(mapping_result)

    field_accuracy_result = None
    if ground_truth_path and mapping_result.get("data"):
        gt_path = Path(ground_truth_path)
        if gt_path.exists():
            try:
                with open(gt_path, encoding="utf-8") as gt_file:
                    ground_truth = json.load(gt_file)
                field_accuracy_result = evaluate_fields(
                    ground_truth,
                    mapping_result["data"],
                )
            except Exception as exc:
                field_accuracy_result = {"error": str(exc)}
        else:
            field_accuracy_result = {"error": f"Ground truth file not found: {gt_path}"}

    summary = {
        "file_name": fp.name,
        "file_stem": fp.stem,
        "page_count": len(all_results),
        "pages": pages_out,
        "avg_confidence": ocr_stats["avg_confidence"],
        "model_used": ocr_stats["model_used"],
        "any_low_quality": ocr_stats["any_low_quality"],
        "processing_status": "completed",
        "automation_status": doc_eval.get("status"),
        "accuracy": {
            "document_status": doc_eval.get("status"),
            "mapping_allowed": doc_eval.get("mapping_allowed"),
            "text_source": doc_eval.get("text_source"),
            "reasons": doc_eval.get("reasons", []),
        },
        **mapping_fields,
        "field_accuracy": field_accuracy_result,
        "total_time": round(total_time, 3),
        "generated_at": datetime.now().isoformat(),
    }

    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    job_id = str(uuid.uuid4())
    logger.log_processing(
        job_id=job_id,
        file_name=fp.name,
        file_type=metadata.get("file_type", "unknown"),
        page_count=len(all_results),
        ocr_model=ocr_stats["model_used"] or "none",
        ocr_confidence=ocr_stats["avg_confidence"],
        doc_type=metadata.get("pdf_type", "unknown"),
        routing_action=metadata.get("pdf_routing_action", "unknown"),
        elapsed_sec=total_time,
        manual_review=any(
            (p.get("handwriting") or {}).get("manual_review")
            for p in all_results
        ),
        review_reasons=[
            reason
            for p in all_results
            for reason in (p.get("handwriting") or {}).get("review_reasons", [])
        ],
        extra={
            "mapping_status": mapping_status,
            "mapped_output_path": str(mapped_output_path) if mapped_output_path else None,
            "any_low_quality": ocr_stats["any_low_quality"],
            "automation_status": doc_eval.get("status"),
            "gate_reasons": doc_eval.get("reasons", []),
            "text_source": doc_eval.get("text_source"),
            "mapping_skipped": mapping_status == "skipped",
        },
    )

    return {
        "file_name": fp.name,
        "page_count": len(all_results),
        "results": all_results,
        "total_time": total_time,
        "summary_path": str(out_path),
        "processing_status": "completed",
        "automation_status": doc_eval.get("status"),
        "accuracy": summary["accuracy"],
        "field_accuracy": field_accuracy_result,
        "any_low_quality": ocr_stats["any_low_quality"],
        **mapping_fields,
    }
