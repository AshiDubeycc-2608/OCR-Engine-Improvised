---
name: OCR Accuracy Phase 1
overview: "Implement Phase 1 correctness fixes from the OCR Engine Accuracy Report: native PDF text bypass, deduplicate PDF routing, align CLI with API (boilerplate path, single-document mapping, debug panel), without adding the accuracy gate yet."
todos:
  - id: c1-native-text
    content: "C1: Wire native PDF text in data_loading.py + model.process_loaded_file(); stop load_pdf fallback for text_only"
    status: completed
  - id: c5-dedupe-routing
    content: "C5: Delete duplicate classify_pdf_type (L161-247) and _route_table_heavy (L577-591) in pdf_analyzer.py"
    status: completed
  - id: c3-boilerplate-path
    content: "C3: Use Path(__file__).parent / boilerplate.json in main.py"
    status: completed
  - id: h9-cli-mapping
    content: "H9: Move map_ocr_result outside page loop; concatenate all page text; single Gemini call"
    status: completed
  - id: h10-debug-panel
    content: "H10: Fix build_debug_panel to use enhanced_gray and binary keys"
    status: completed
  - id: cli-unify-api
    content: Refactor main.py page loop to use process_loaded_file(loaded) like fast_api.py
    status: completed
  - id: verify-phase1
    content: Verify text_only PDF, table_heavy partial render, multi-page CLI mapping, debug panel columns
    status: completed
isProject: false
---

# OCR Engine Accuracy — Phase 1 Fix Plan

Based on [OCR_Engine_Accuracy_Report (1).pdf](OCR_Engine_Accuracy_Report%20(1).pdf). You chose **Phase 1 only** — correctness bugs first; `root/accuracy.py` quality gate deferred to a follow-up.

## Current vs target (Phase 1 scope)

```mermaid
flowchart TD
    subgraph today [Today - broken paths]
        A1[text_only PDF] --> B1[rendered_images empty]
        B1 --> C1[load_pdf fallback 3x render]
        C1 --> D1[EasyOCR on native text]
        D1 --> E1[Gemini sees lossy OCR]
    end
    subgraph phase1 [Phase 1 - target]
        A2[text_only PDF] --> B2[native_text_by_page attached]
        B2 --> C2[process_loaded_file injects native OCR]
        C2 --> D2[Skip rasterization + OCR]
        D2 --> E2[Gemini sees pdfplumber text]
    end
```

---

## Issues in scope (5 fixes)

| ID | Issue | Status in repo | Fix |
|----|-------|----------------|-----|
| **C1** | Digital PDF text discarded; OCR runs anyway | Confirmed — [`get_pages_for_preprocessing`](root/pdf_analyzer.py) returns `[]` → [`load_pdf_smart`](root/data_loading.py) falls back to [`load_pdf`](root/data_loading.py) | Native text path + stop blind fallback |
| **C5** | Duplicate `classify_pdf_type` / `_route_table_heavy` — BUG-14 fix dead | Confirmed — second `_route_table_heavy` at L577 overwrites lazy version at L390 | Delete dead copies |
| **C3** | CLI boilerplate path fragile | Partially fixed (`"boilerplate.json"` relative) — still not robust like API | Use `PROJECT_ROOT / "boilerplate.json"` |
| **H9** | CLI maps per page inside loop | Confirmed — [`main.py` L594-603](main.py) | Map once after all pages |
| **H10** | Debug panel shows same image for ENHANCED and BINARY | Confirmed — [`main.py` L614-615](main.py) | Use `enhanced_gray` + `binary` keys |

**Deferred (Phase 2):** C4 accuracy gate, C2 explicit `pdf_intelligence` merge in `_collect_ocr_text`, H6-H8, M1-M6.

---

## Fix 1 — Native PDF text path (C1)

**Root cause chain:**
1. [`_route_text_only`](root/pdf_analyzer.py) sets `rendered_images: []` and fills `extracted_text`
2. [`get_pages_for_preprocessing`](root/pdf_analyzer.py) only reads `rendered_images` → empty list
3. [`load_pdf_smart`](root/data_loading.py) L154-156: `if not images: images = load_pdf(...)` — re-renders every page

**Changes:**

### [`root/data_loading.py`](root/data_loading.py)
- In `load_pdf_smart`, **do not** call `load_pdf()` when routing is `extract_text_direct` (native text available).
- Build a `native_text_by_page: dict[int, str]` from `pdf_result["extracted_text"]` keys (`page_1`, `page_2`, …).
- When `rendered_images` is non-empty, align page indices with rendered page numbers.
- Attach `native_text_by_page` on the returned `load_file()` dict (alongside `pdf_intelligence`).

### [`root/model.py`](root/model.py) — `process_loaded_file()`
- Accept optional `native_text_by_page` from `loaded`.
- For each page index `idx`:
  - If native text exists and is non-empty **and** no rendered image for that page → inject synthetic OCR:
    ```python
    {"text": native, "confidence": 1.0, "quality_score": 1.0,
     "model": "pdfplumber", "source": "native", "success": True}
    ```
  - Skip `process_document_ocr()` for that page (still run lightweight preprocessing only if an image exists for handwriting/debug).
- When images exist (scanned/table-heavy pages), keep current OCR path.

### [`main.py`](main.py) — unify with API
- Replace the manual per-image loop (L541-571) with `model.process_loaded_file(loaded)` — same entry point as [`fast_api.py` L292-293](root/fast_api.py).
- Keeps CLI and API behavior aligned and ensures C1 applies to both.

**Acceptance:** A digital/text-only PDF should show `model: pdfplumber`, `source: native`, no EasyOCR call, and no 3× fitz re-render fallback.

---

## Fix 2 — Delete duplicate PDF routing (C5)

In [`root/pdf_analyzer.py`](root/pdf_analyzer.py):

| Delete | Keep |
|--------|------|
| First `classify_pdf_type` (L161–247) | BUG-13 version (L304+) — `text_only` before `table_heavy` |
| Second `_route_table_heavy` (L577–591) — renders **all** pages | BUG-14 version (L390–428) — lazy render only `no_text_pages` |

After deletion, verify `process_pdf_smart()` still routes to the remaining functions (no import/name breakage).

**Acceptance:** Table-heavy PDF with 80 text + 20 image pages renders ~20 pages, not 100.

---

## Fix 3 — CLI boilerplate path (C3)

In [`main.py`](main.py), add at top (match API):

```python
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent
BOILERPLATE_PATH = PROJECT_ROOT / "boilerplate.json"
```

Replace `"boilerplate.json"` string with `str(BOILERPLATE_PATH)`.

---

## Fix 4 — CLI mapping once per document (H9)

Move `map_ocr_result()` **out of** the page loop to after all pages are processed (before summary JSON write ~L684).

- Collect text like API's `_collect_ocr_text`:
  ```
  PAGE 1:\n<text>\n\nPAGE 2:\n<text>
  ```
- Call `run_mapping_pipeline()` once (or `map_ocr_result` with a synthetic `{"text": combined}` dict).
- Write to `outputs/mapped/{stem}_mapped.json` (match API pattern) instead of overwriting `outputs/mapped_output.json` each page.

**Acceptance:** 3-page doc → 1 Gemini call, mapped JSON contains all pages.

---

## Fix 5 — Debug panel columns (H10)

In [`main.py`](main.py) L612-616, change:

```python
enhanced=preprocess_result["enhanced_gray"],  # or enhanced from preprocessing dict
binary=preprocess_result["binary"],
final=preprocess_result["final"],
```

(`preprocess_document` returns keys: `original_gray`, `enhanced_gray`, `binary`, `processed`, `final` per [`root/preprocessing.py`](root/preprocessing.py).)

---

## Files touched (Phase 1)

| Action | File |
|--------|------|
| EDIT | [`root/data_loading.py`](root/data_loading.py) — native text passthrough, conditional fallback |
| EDIT | [`root/model.py`](root/model.py) — native text injection, skip OCR |
| EDIT | [`root/pdf_analyzer.py`](root/pdf_analyzer.py) — remove duplicate functions |
| EDIT | [`main.py`](main.py) — use `process_loaded_file`, boilerplate path, mapping outside loop, debug panel |

No new files in Phase 1.

---

## Verification plan

1. **text_only PDF** — routing `extract_text_direct`, native text in output, no EasyOCR model in pages
2. **table_heavy PDF** — only no-text pages rendered (check page count in logs/metadata)
3. **CLI multi-page doc** — single mapped JSON with all page text
4. **Debug PNG** — ENHANCED and BINARY columns show different images
5. **API regression** — existing `/process` endpoint still returns completed status with OCR summary

Manual test files available in repo: [`Batch24/`](Batch24/) PDFs.

---

## Phase 2 follow-up (not in this PR)

When ready, add [`root/accuracy.py`](root/accuracy.py) with `evaluate_document()`, wire gate in `_run_mapping()` and CLI, merge `pdf_intelligence` in `_collect_ocr_text()`, expose `any_low_quality` in API response, remove CLI `manual_review` fallback (H6), tune quality heuristics (H8).
