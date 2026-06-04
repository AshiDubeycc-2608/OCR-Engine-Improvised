---
name: OCR Pipeline Phase 2-3
overview: "Fix all remaining accuracy-report issues (Phase 2 + 3): repair broken Gemini mapping, unify CLI/API pipeline logic, enable hybrid PDF routing for mixed documents, add the accuracy gate, improve OCR quality signals, and propagate mapping failures correctly."
todos:
  - id: fix-gemini-mapping
    content: Fix root/mapping.py Gemini API call (client.models.generate_content with model= param); add MappingError for M4
    status: completed
  - id: hybrid-pdf-routing
    content: Add _route_hybrid for mixed PDFs in pdf_analyzer.py; fix fitz leak; prefer native text in model.py
    status: completed
  - id: unify-pipeline
    content: Unify collect_document_text + run_mapping_stage in pipeline.py; refactor fast_api.py to use shared path; attach handwriting in CLI
    status: completed
  - id: accuracy-gate
    content: Create root/accuracy.py; wire gate before Gemini in CLI+API; expose any_low_quality and automation_status (C4, H7)
    status: completed
  - id: quality-heuristics
    content: Augment estimate_text_quality / is_valid_ocr_result with domain-aware checks (H8)
    status: completed
  - id: medium-fixes
    content: M5 keep_null_fields in mapping; H6 remove manual_review fallbacks in debug_panel.py and reporting.py
    status: completed
  - id: verify-batch24
    content: Verify 867.pdf, 876.pdf, 889.jpeg and API /upload/single response shape
    status: completed
isProject: false
---

# OCR Engine — Phase 2 + 3 Remediation Plan

## Current state

**Phase 1 (done):** C1 native-text bypass, C3 boilerplate path, C5 deduped routing, H9 single-document mapping, H10 debug panel — all implemented in [`root/pipeline.py`](root/pipeline.py), [`root/data_loading.py`](root/data_loading.py), [`root/model.py`](root/model.py), [`root/pdf_analyzer.py`](root/pdf_analyzer.py).

**Runtime evidence that the pipeline is still broken end-to-end:**

| File | OCR | Mapping | Root cause |
|------|-----|---------|------------|
| `867.pdf` | `pdfplumber` (correct) | **failed** | Gemini API misuse in [`root/mapping.py`](root/mapping.py) L18-19, L166 |
| `876.pdf` | `easyocr` (wrong) | **failed** | Classified `mixed` → [`_route_image_based`](root/pdf_analyzer.py) renders all pages, sets `extracted_text: {}` |
| `889.jpeg` | `easyocr` 0.44 conf | **failed** | No quality gate; garbage text still sent to Gemini |

The core architectural gap from the report remains: **layers compute signals but do not gate downstream decisions**.

```mermaid
flowchart TD
    subgraph today [Today]
        OCR[OCR + handwriting scores] --> Map[Gemini mapping]
        Map --> Done["status: completed / failed"]
    end
    subgraph target [Target]
        OCR2[OCR + handwriting + pdf_intel] --> Gate[evaluate_document]
        Gate -->|allowed| Map2[Gemini mapping]
        Gate -->|blocked| Skip["mapping_status: skipped + reasons"]
        Map2 --> Done2["automation_status + processing_status"]
    end
```

---

## Fix 1 — Repair Gemini mapping (blocks all structured output)

**Problem:** [`root/mapping.py`](root/mapping.py) assigns `MODEL = client.models.generate_content` then calls `MODEL.generate_content(...)` — invalid double indirection. Every document with good OCR still gets `mapping_status: "failed"` (confirmed on `867.pdf`).

**Change:**

```python
from google.genai import types

response = client.models.generate_content(
    model=GEMINI_MODEL,
    contents=prompt,
    config=types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_SECONDS * 1000),
    ),
)
```

- Remove the `MODEL` alias entirely.
- Raise a clear exception from `map_text_to_json()` on API errors (feeds M4).
- Validate `GEMINI_API_KEY` at call time with an actionable error message.

**Acceptance:** `867.pdf` produces a non-empty file at `outputs/mapped/867_*_mapped.json`.

---

## Fix 2 — Hybrid routing for mixed PDFs (extends C1/C2)

**Problem:** [`_route_image_based`](root/pdf_analyzer.py) (used for `mixed` and `image_based`) always renders **all** pages and sets `extracted_text: {}`. Documents like `876.pdf` (digital text + logos/signatures) are misclassified as `mixed` and lose pdfplumber text entirely.

**Change in [`root/pdf_analyzer.py`](root/pdf_analyzer.py):**

1. Extract shared helper `_route_hybrid(pdf_path, analysis, classification, routing_action)`:
   - Call `extract_text_from_pdf()` for all pages.
   - Lazy-render **only** pages where `has_text == False` (same pattern as BUG-14 `_route_table_heavy`).
   - Attach `extracted_tables` from pdfplumber.
2. Wire routing:
   - `mixed` → `_route_hybrid(..., "render_pages_then_ocr")`  *(hybrid, not full render)*
   - `image_based` (scanned: `image_ratio >= 0.6 and text_ratio < 0.3`) → keep full render via existing `_route_image_based`
3. Fix resource leak in [`extract_images_from_pdf`](root/pdf_analyzer.py) L405-419: use `with fitz.open(...)` context manager.

**Change in [`root/model.py`](root/model.py) L241-255 — native text priority:**

When a page has both `native_text` (≥ `MIN_TEXT_CHARS`) and a rendered image, **prefer native text** and skip OCR. Only run OCR when native text is absent or below threshold.

```python
if native_text and len(native_text) >= MIN_TEXT_CHARS:
    pre = _empty_preprocessing()
    ocr = _native_ocr_result(native_text)
elif img is not None:
    out = process_document_ocr(img, order)
    ...
```

Import `MIN_TEXT_CHARS` from `pdf_analyzer` (or duplicate constant to avoid circular import).

**Acceptance:** `876.pdf` uses `pdfplumber` on text-bearing pages; only image-only pages use EasyOCR.

---

## Fix 3 — Unified text collection (C2) + pipeline deduplication

**Problem:** `_collect_ocr_text()` is duplicated in [`root/pipeline.py`](root/pipeline.py) L29-35 and [`root/fast_api.py`](root/fast_api.py) L191-197. Neither merges `pdf_intelligence['extracted_text']` or `extracted_tables`.

**Change:** Add shared functions to [`root/pipeline.py`](root/pipeline.py) (or new [`root/pipeline_core.py`](root/pipeline_core.py) if preferred):

```python
def collect_document_text(pages, pdf_intelligence=None) -> str:
    # 1. Per-page OCR text (existing PAGE N: headers)
    # 2. Fallback/merge: pdf_intelligence["extracted_text"] for pages missing OCR text
    # 3. Append formatted table blocks from pdf_intelligence["extracted_tables"]
```

Refactor [`root/fast_api.py`](root/fast_api.py) `_run_mapping()` to import and use the same `run_mapping_stage()` that CLI uses — single code path for mapping, gating, and output paths.

Attach handwriting results in CLI before mapping (mirror API's `_attach_handwriting`) so the gate has full page context.

---

## Fix 4 — Accuracy gate module (C4, H7)

**Create [`root/accuracy.py`](root/accuracy.py)** per report Section 5:

| Function | Responsibility |
|----------|----------------|
| `evaluate_page(page, pdf_intel)` | Per-page reasons: `insufficient_text`, `ocr_low_quality`, `ocr_low_confidence`, `handwriting_review`, `image_too_blurry` |
| `evaluate_document(pages, pdf_intel)` | Document-level decision; **worst page wins** for `mapping_allowed` |

**Starting thresholds** (from report, tunable later in H8):
- Min text length: 20 chars/page
- OCR confidence gate: 0.55 (stricter than model's 0.35 accept threshold)
- Reject mapping when `warning == "low-quality"`
- Block when `handwriting.manual_review == True`
- Block when `blur_score < 80`

**Wire gate** in shared `run_mapping_stage()` (used by CLI + API):

```python
doc_eval = evaluate_document(pages, pdf_intel)
if not doc_eval["mapping_allowed"]:
    return {"status": "skipped", "reason": "quality_gate", "review_reasons": doc_eval["reasons"], ...}
```

**H7 — expose quality flags:**
- Add `any_low_quality`, `automation_status`, and `accuracy` block to API response in [`root/fast_api.py`](root/fast_api.py).
- Add same fields to CLI summary JSON in [`root/pipeline.py`](root/pipeline.py).
- Log gate decisions via [`root/logger.py`](root/logger.py) `extra=` (`gate_reasons`, `text_source`, `mapping_skipped`).

**Acceptance:** `889.jpeg` → `mapping_status: "skipped"`, `reason: "quality_gate"`, no Gemini call.

---

## Fix 5 — OCR quality heuristics (H8)

**Change [`root/model.py`](root/model.py) `estimate_text_quality()` / `is_valid_ocr_result()`:**

Augment alphanumeric ratio with domain-aware checks for ESG/utility documents:
- Minimum token count (e.g. ≥ 5 whitespace-separated tokens)
- Digit density check (utility bills expect numbers)
- Keyword bonus: `kwh`, `invoice`, `gcv`, `consumption`, `units`, `bill` (case-insensitive)

Tune accept thresholds slightly: confidence ≥ 0.40, composite quality ≥ 0.40 (composite = weighted blend of char ratio + keyword/digit signals).

Mark results with `warning: "low-quality"` when composite score fails even if text is non-empty (existing path already tags this).

---

## Fix 6 — Medium fixes (M4, M5, H6 cleanup)

| ID | File | Change |
|----|------|--------|
| **M4** | [`root/mapping.py`](root/mapping.py) | `map_text_to_json` raises `MappingError` on API/parse failure; `run_mapping_pipeline` returns structured error dict instead of silent `None` |
| **M5** | [`root/mapping.py`](root/mapping.py) | Add `keep_null_fields: bool = False` to `remove_empty_fields()`; pass `True` when saving mapped output so QA can distinguish "not found" vs "omitted" |
| **H6** | [`root/debug_panel.py`](root/debug_panel.py), [`root/reporting.py`](root/reporting.py) | Remove fallback `manual_review` recomputation (L119-121 / L25-28); trust `handwriting_detector` value; default to `True` + log warning if key missing |

**Deferred (per your scope choice):** M1 PaddleOCR re-enable, M3 persistent job store.

---

## Files to modify

| Action | File |
|--------|------|
| **CREATE** | [`root/accuracy.py`](root/accuracy.py) |
| **EDIT** | [`root/mapping.py`](root/mapping.py) — Gemini fix, M4/M5 |
| **EDIT** | [`root/model.py`](root/model.py) — native priority, H8 quality |
| **EDIT** | [`root/pdf_analyzer.py`](root/pdf_analyzer.py) — hybrid mixed routing, fitz leak |
| **EDIT** | [`root/pipeline.py`](root/pipeline.py) — unified text collection, gate wiring, handwriting attach, enriched summary |
| **EDIT** | [`root/fast_api.py`](root/fast_api.py) — import shared pipeline functions, enhanced response shape |
| **EDIT** | [`root/logger.py`](root/logger.py) — log gate metadata |
| **EDIT** | [`root/debug_panel.py`](root/debug_panel.py), [`root/reporting.py`](root/reporting.py) — H6 cleanup |

No changes to [`main.py`](main.py) (already delegates to `pipeline.py`).

---

## Verification plan

Run after implementation (requires `GEMINI_API_KEY` in `.env`):

1. **`867.pdf`** — `pdfplumber` OCR, mapping **completed**, valid mapped JSON
2. **`876.pdf`** — text pages use `pdfplumber`; mapping **completed** with full multi-page text
3. **`889.jpeg`** — OCR runs but mapping **skipped** with `quality_gate` reasons; summary shows `any_low_quality: true`
4. **API regression** — `POST /upload/single` returns `processing_status`, `automation_status`, `accuracy` block
5. **Table-heavy PDF** (Batch24) — only no-text pages rendered (Phase 1 C5 regression)

```bash
python main.py Batch24/867.pdf
python main.py Batch24/876.pdf
python main.py Batch24/889.jpeg
```
