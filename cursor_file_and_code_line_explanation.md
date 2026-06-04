# File and code line explanation
_Exported on 6/3/2026 at 14:16:08 GMT+5:30 from Cursor (3.3.30)_

---

**User**

explain me in detail what file has what inside it and which code line is doing what (necessary ones)

---

**Cursor**

Exploring the project structure and key files to explain what each contains and what the important code does.


# OCR Engine — Project Walkthrough

This is an **ESG/industrial document OCR pipeline**: load documents (images or PDFs), analyze PDFs intelligently, preprocess images, run OCR (EasyOCR primary), detect handwritten vs printed text, optionally map extracted text into a structured JSON schema via **Google Gemini**, and expose everything through a **CLI** (`main.py`) or **FastAPI** (`root/fast_api.py`).

```mermaid
flowchart LR
    A[Upload / CLI] --> B[data_loading]
    B --> C{PDF?}
    C -->|yes| D[pdf_analyzer]
    C -->|image| E[OpenCV images]
    D --> E
    E --> F[preprocessing]
    F --> G[model OCR]
    G --> H[handwriting_detector]
    G --> I[mapping Gemini]
    F --> J[logger]
    G --> J
```

---

## Root-level files

### `main.py` — CLI entry point

Runs the full pipeline from the command line: `python main.py <file> [--no-save]`.

| Lines | Role |
|-------|------|
| **9–14** | Imports loaders, preprocessing, handwriting detector, logger, mapping. |
| **17–103** | `BOILERPLATE` — in-memory JSON template for ESG fields (energy, ash, invoices, etc.). Duplicates `boilerplate.json`. |
| **107–116** | `to_bgr()` — grayscale → 3-channel BGR for OpenCV display. |
| **120–140** | `fit_image()` — scales image to fit max width/height without upscaling. |
| **144–168** | `create_banner()` — colored label bar on debug panels. |
| **218–300** | `build_debug_panel()` — 4-column visual: original → enhanced → binary → final OCR. |
| **304–328** | `save_preview()` — writes debug PNG to `outputs/previews/`. |
| **479–753** | **`run_pipeline()`** — main orchestration (see below). |
| **756–777** | `if __name__ == "__main__"` — parses argv, calls `run_pipeline()`. |

**`run_pipeline()` flow (lines 479–753):**

1. **486–512** — Validate file exists; print type/size via `get_file_type()`.
2. **516–519** — `load_file(..., use_pdf_intelligence=True)` — pages + metadata.
3. **541–656** — Per page:
   - **553–571** — Dynamic import of `root.model`; calls `process_document_ocr()` (or fallback compose).
   - **594–603** — `map_ocr_result()` — sends OCR text to Gemini mapping (note: hardcoded path `/home/aditya/AI-OCR/boilerplate.json` on line 599 — should use project `boilerplate.json` on Windows).
   - **606** — `detect_handwriting()` on enhanced grayscale.
   - **612–634** — Build/save debug comparison panel.
4. **684–731** — Write per-file OCR summary JSON to `outputs/results/`.
5. **734–745** — `logger.log_processing()` — audit trail.

---

### `boilerplate.json`

Target JSON schema for **structured extraction** (ESG/utility/industrial records): `FileName`, `DataType`, quantities, GCV, moisture, invoice fields, tables, etc. All fields start as `null`; Gemini fills them from OCR text.

---

### `requirement.txt`

Python dependencies: OpenCV, NumPy, Pillow, PyMuPDF, pdfplumber, PaddleOCR/EasyOCR, PyTorch, FastAPI, `google-generativeai`, etc.

---

### `.gitignore`

Standard ignores (outputs, env, caches) — not part of runtime logic.

---

## `root/` package — core logic

### `root/data_loading.py` — File intake

| Lines | Role |
|-------|------|
| **18–20** | Allowed types: `.jpeg`, `.jpg`, `.png`, `.pdf`; max 20 MB. |
| **23–33** | Custom exceptions for validation failures. |
| **37–58** | `validate_file()` — exists, extension, non-empty, size cap. |
| **62–74** | `get_file_metadata()` — name, size, timestamps. |
| **78–85** | `load_jpeg_jpg()` — `cv2.imread`. |
| **89–104** | `load_png()` — handles RGBA transparency on white background. |
| **119–145** | `load_pdf()` — PyMuPDF render at **3×** scale → BGR numpy arrays. |
| **150–158** | `load_pdf_smart()` — uses `pdf_analyzer` routing; falls back to dumb render if no images. |
| **162–211** | **`load_file()`** — master loader: images direct; PDFs optionally smart; attaches `pdf_type`, `pdf_routing_action`, etc. |
| **215–244** | `load_multiple_files()` — batch with per-file error capture. |

---

### `root/pdf_analyzer.py` — PDF intelligence

Decides **how** to handle a PDF before OCR (text extract vs render vs tables vs embedded files).

| Lines | Role |
|-------|------|
| **27–29** | `_count_page_text()` — extractable chars via PyMuPDF. |
| **33–46** | `_count_page_images()` — embedded images above min area. |
| **50–63** | `_count_page_lines()` — horizontal/vertical lines (table cues). |
| **67–86** | `_extract_page_tables()` — pdfplumber table → headers/rows. |
| **90–111** | `_analyze_single_page()` — per-page summary. |
| **115–157** | `analyze_pdf_content()` — full PDF scan + aggregates. |
| **161–247 / 304–385** | `classify_pdf_type()` — **defined twice** (second definition wins). Rules: embedded files → table_heavy → text_only → image_based → mixed. Each returns `routing_action`. |
| **474–488** | `_render_page_to_bgr()` — page → image at given DPI. |
| **492–509** | `extract_images_from_pdf()` — all pages rendered for OCR. |
| **527–536** | `extract_text_from_pdf()` — direct text for digital PDFs. |
| **539–613** | `_route_*()` helpers — build result dict per routing strategy. |
| **617–653** | **`process_pdf_smart()`** — analyze → classify → route → attach metadata. |
| **656–660** | `pdf_needs_ocr()` — true if routing needs image OCR. |
| **677–681** | `get_pages_for_preprocessing()` — pulls BGR images from `rendered_images`. |

---

### `root/preprocessing.py` — Image cleanup for OCR

| Lines | Role |
|-------|------|
| **7–14** | Thresholds: min width 1600, blur/noise/shadow/skew limits. |
| **18–38** | `normalize_image_size()` — upscale narrow images. |
| **55–64** | `estimate_blur()` — Laplacian variance (higher = sharper). |
| **68–85** | `estimate_noise()` — std of high-frequency residual. |
| **99–116** | `detect_shadow()` — illumination variation score. |
| **120–164** | `detect_skew()` — Hough lines → median angle. |
| **168–205** | `remove_shadow()` — per-channel illumination normalize. |
| **209–220** | `enhance_contrast()` — CLAHE. |
| **224–255** | `remove_noise()` — bilateral or NL-means by noise level. |
| **259–300** | `sharpen_image()` — unsharp mask when blurry. |
| **304–332** | `deskew_image()` — rotate if skew ≥ threshold. |
| **336–349** | `adaptive_binarization()` — adaptive threshold. |
| **353–372** | `clean_morphology()` — open op removes specks. |
| **401–416** | `validate_output()` — reject processed image if edge preservation &lt; 55%. |
| **420–508** | **`preprocess_document()`** — full chain; returns `original_gray`, `enhanced_gray`, `binary`, `processed`, `final`, `metrics`. |
| **581–662** | `run_preprocessing()` — per-page preprocessing + handwriting (no OCR). Used by API `/preprocess/preview`. |

---

### `root/model.py` — OCR engines

| Lines | Role |
|-------|------|
| **5–12** | Optional imports: EasyOCR, PaddleOCR. |
| **15–24** | Lazy init: **Paddle disabled**; **EasyOCR** `Reader(["en"], gpu=False)`. |
| **26–38** | `clean_ocr_text()`, `estimate_text_quality()` — normalize text; alphanumeric ratio. |
| **40–72** | `run_paddle_ocr()` — Paddle path (usually unavailable). |
| **74–99** | `run_easyocr()` — main OCR; `paragraph=False` so confidence scores exist. |
| **101–111** | `is_valid_ocr_result()` — min length, confidence ≥ 0.35, quality ≥ 0.45. |
| **113–154** | `run_fallback_ocr()` — tries engines in order; keeps best low-quality if none pass. |
| **156–161** | `process_document_ocr()` — preprocess + OCR one image. |
| **163–190** | **`process_loaded_file()`** — all pages from `load_file()` dict; builds page list for API. |

---

### `root/handwriting_detector.py` — Printed vs handwritten

Uses **10 computer-vision signals** (stroke width, curvature, slant, loops, etc.), weighted voting, and manual-review flags.

| Lines | Role |
|-------|------|
| **5–42** | Thresholds and `SIGNAL_WEIGHTS`. |
| **195–295** | `_signal_stroke_width()` — distance transform stroke variability. |
| **430–481** | `_signal_contour_irregularity()` — solidity of letter blobs. |
| **484–546** | `_signal_curvature_variance()` — contour curvature. |
| **997–1172** | `_aggregate_votes()` — weighted score → `printed` / `handwritten` / `uncertain`. |
| **1244–1468** | **`detect_handwriting()`** — resize → quality metrics → table detection → binarize → run all signals → return label, confidence, `manual_review`, `signal_votes`. |

**Manual review** when confidence &lt; 0.52, label uncertain, or &lt; 2 signals fired (lines 1397–1408).

---

### `root/mapping.py` — OCR text → structured JSON (Gemini)

| Lines | Role |
|-------|------|
| **6–24** | Load `GEMINI_API_KEY` from `.env`; model `gemini-3.1-flash-lite`. |
| **31–41** | `load_json()` — read boilerplate/output. |
| **68–116** | `remove_empty_fields()` — strip nulls/empty recursively. |
| **123–154** | `create_mapping_prompt()` — instructs Gemini to map OCR → schema without hallucination. |
| **161–206** | `map_text_to_json()` — API call, strip markdown fences, `json.loads`. |
| **213–314** | **`run_mapping_pipeline()`** — load boilerplate → Gemini → clean → save. |
| **321–344** | `map_ocr_result()` — wrapper taking `ocr_result["text"]`. |

Requires `GEMINI_API_KEY` in environment for mapping to work.

---

### `root/logger.py` — Persistent JSON logs

| Lines | Role |
|-------|------|
| **7–14** | Log paths: `outputs/logs/processing_log.json`, `error_log.json`; thread lock. |
| **17–54** | `_read_log` / `_write_log` / `_append_entry` — atomic append via temp file. |
| **58–87** | `log_processing()` — successful pipeline runs. |
| **91–137** | `log_preprocessing_event()`, `log_pdf_analysis()`. |
| **141–178** | `log_error()`, `log_validation_error()`. |
| **181–241** | Query helpers: `get_recent_processing`, `get_log_stats`, etc. |

---

### `root/fast_api.py` — HTTP API (port 8001)

| Lines | Role |
|-------|------|
| **52–63** | FastAPI app + CORS `*`. |
| **66** | `_job_store` — in-memory job status (not production-durable). |
| **69–104** | Upload save, extension/size checks. |
| **108–146** | `_page_summary()` — flatten page dict for JSON response. |
| **281–351** | **`_run_pipeline()`** — `load_file` → `model.process_loaded_file` → handwriting attach → mapping → save result → log. |
| **355–371** | `_background_pipeline()` — async job wrapper. |
| **375–386** | `GET /health` |
| **390–424** | `POST /upload/single` — sync full pipeline |
| **427–455** | `POST /upload/single/async` — returns `job_id`, poll `/status/{id}` |
| **459–519** | `POST /upload/batch` — up to 10 files |
| **534–597** | `POST /analyze/pdf` — PDF intelligence only |
| **601–645** | `POST /preprocess/preview` — metrics, no OCR |
| **665–671** | `uvicorn.run` on `0.0.0.0:8001` |

---

## How the two entry points differ

| Aspect | `main.py` (CLI) | `fast_api.py` (API) |
|--------|-----------------|-------------------|
| Preprocessing import | `preprocess_document` via `model` | `model.process_loaded_file` |
| Mapping path | Hardcoded Linux path (bug on Windows) | `PROJECT_ROOT / "boilerplate.json"` |
| Handwriting | Always per page | `_attach_handwriting` if missing |
| Output | Console + preview PNGs + `outputs/results/` | JSON response + `outputs/results/`, `outputs/mapped/` |

---

## Typical data flow (API upload)

1. File saved under `uploads/{job_id}/`.
2. `load_file()` → images list + PDF metadata.
3. For PDFs, `process_pdf_smart()` may extract text directly or render pages at 300 DPI.
4. Each page: `preprocess_document()` → `run_fallback_ocr()` (EasyOCR).
5. `detect_handwriting()` on enhanced gray.
6. All page texts concatenated → `run_mapping_pipeline()` → Gemini → `outputs/mapped/{stem}_{job_id}_mapped.json`.
7. `logger.log_processing()` appends to processing log.

---

## Outputs on disk

| Path | Contents |
|------|----------|
| `uploads/{job_id}/` | Uploaded originals |
| `outputs/previews/` | CLI debug 4-panel images |
| `outputs/results/` | OCR summaries per job/file |
| `outputs/mapped/` | Gemini-mapped JSON |
| `outputs/logs/` | `processing_log.json`, `error_log.json` |

---

## Notable issues (for your awareness)

1. **`main.py` line 599** — boilerplate path is a fixed Linux path; use `boilerplate.json` in the project root on your machine.
2. **`pdf_analyzer.py`** — `classify_pdf_type` and `_route_table_heavy` appear **twice**; Python uses the last definition (the “FIX BUG-13/14” versions for classify, but an older `_route_table_heavy` at 577 may override the lazy-render version at 390 depending on order — worth cleaning if table-heavy PDFs behave oddly.
3. **Mapping** needs `GEMINI_API_KEY` in `.env`.
4. **PaddleOCR** is intentionally not initialized; **EasyOCR** is the active engine.

If you want, I can go deeper on one file (e.g. only `handwriting_detector` signals, or only the PDF routing rules) or trace a single request line-by-line with a sample PDF.

---

**User**

i am supposed to go through the code base and then come up with a plan to correct the accuracy logic and also prepare an one pager document as to what you understand by it
pls explain me the errors also and also what issue they cause in a bigger picture even the errors in coding lines

---

**Cursor**

Reviewing accuracy-related logic and scanning the codebase for concrete bugs and their impact.


# OCR Engine: Accuracy Logic Review, Errors, and Correction Plan

## One-pager — What this system is and what “accuracy” means here

**Purpose:** Ingest industrial/ESG documents (images + PDFs), extract text, classify document quality (printed vs handwritten, blur, skew, PDF type), and map text into a fixed JSON schema (`boilerplate.json`) via Gemini.

**“Accuracy” today is split across four layers that are not unified:**

| Layer | What it measures | Where it lives |
|--------|------------------|----------------|
| **PDF routing** | Is the PDF digital text, scanned, tables, embedded files? | `pdf_analyzer.py` → `routing_action` |
| **Image preprocessing** | Blur, noise, contrast, skew, shadow | `preprocessing.py` → `metrics` |
| **OCR quality** | Engine confidence + alphanumeric ratio | `model.py` → `confidence`, `quality_score`, `warning` |
| **Handwriting** | Printed vs handwritten + manual review | `handwriting_detector.py` → `label`, `manual_review` |
| **Structured output** | Gemini fills JSON from OCR text | `mapping.py` (no quality gate) |

**End-to-end flow (intended vs actual):**

```mermaid
flowchart TB
    subgraph intended [Intended]
        A1[PDF classify] --> B1{text_only?}
        B1 -->|yes| C1[Use pdfplumber text]
        B1 -->|no| D1[Render + OCR]
        C1 --> E1[Quality gate]
        D1 --> E1
        E1 -->|pass| F1[Gemini mapping]
        E1 -->|fail| G1[Manual review]
    end
    subgraph actual [Actual today]
        A2[PDF classify] --> B2[Always get images]
        B2 --> C2[OCR every page]
        C2 --> D2[Gemini even if low OCR quality]
    end
```

**Big-picture gap:** PDF intelligence and OCR quality scores are **computed but rarely used to change behavior**. Mapping and “success” responses can proceed on weak OCR, which drives **wrong structured data** (the highest business risk), not just bad previews.

---

## Errors and issues (by severity)

### Critical — breaks correctness or bypasses designed accuracy

#### 1. Digital PDF text is discarded; OCR runs anyway

**Where:** `data_loading.py` 150–156, `pdf_analyzer.py` 539–551, `model.py` 163–190, `fast_api.py` 228–229

**What happens:**

- For `text_only` PDFs, `_route_text_only()` fills `extracted_text` and sets `rendered_images: []`.
- `get_pages_for_preprocessing()` only reads `rendered_images` → empty list.
- Fallback: `load_pdf()` re-renders every page at 3× and runs EasyOCR.

**Bigger picture:** Native text extraction (accurate, fast) is replaced by lossy rasterization + OCR. Numbers, tables, and legal wording get corrupted; confidence scores reflect OCR noise, not true document quality. PDF routing looks smart in metadata but **does not improve accuracy**.

---

#### 2. Mapping never uses `extracted_text` from PDF intelligence

**Where:** `fast_api.py` 228–255, `mapping.py` 327–344

**What happens:** `_run_mapping()` only calls `_collect_ocr_text(pages)`. `pdf_intelligence["extracted_text"]` is never merged.

**Bigger picture:** Even if you fix loading, Gemini still only sees OCR output. **Structured ESG fields** (consumption, GCV, invoice IDs) are mapped from the worst text source available.

---

#### 3. Hardcoded boilerplate path in CLI (`main.py`)

**Where:** `main.py` 594–602

```594:602:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\main.py
        mapped_json = map_ocr_result(

            ocr_result=ocr_result,

            boilerplate_json_path=
                "/home/aditya/AI-OCR/boilerplate.json",

            output_json_path=
                "outputs/mapped_output.json"
)
```

**Bigger picture:** On Windows/your machine, mapping **fails or silently skips** while OCR still runs. Operators see OCR text but **no structured JSON**, and logs may still show “pipeline finished.” Accuracy work on OCR is wasted downstream.

**Fix pattern:** Same as API: `Path(__file__).resolve().parent / "boilerplate.json"`.

---

#### 4. Gemini mapping has no OCR/handwriting quality gate

**Where:** `fast_api.py` 299–303, `main.py` 594 (per page), `mapping.py` 332–338 (only checks non-empty text)

**What happens:** Any non-empty OCR string goes to Gemini, including `warning: "low-quality"` results from `model.py` 148–152.

**Bigger picture:** Low-confidence OCR + LLM filling nulls → **plausible but wrong JSON** (hallucinated units, dates, amounts). That is worse than returning `"status": "needs_review"` because consumers may trust mapped output.

---

#### 5. Duplicate `classify_pdf_type` and `_route_table_heavy` (dead + wrong winner)

**Where:** `pdf_analyzer.py` 161–247 vs 304–385; 390–428 vs 577–591

**What happens:** Python keeps the **last** definition. Active `_route_table_heavy` (577+) renders **all pages at 300 DPI** and ignores the lazy “only no-text pages” fix (390–417).

**Bigger picture:**

- Maintenance: engineers read the first function and assume wrong behavior.
- **Table-heavy large PDFs:** memory spikes, slow runs, timeouts; OCR on pages that already have extractable text → **lower accuracy + higher cost**.

---

### High — misleading metrics and inconsistent accuracy signals

#### 6. Two different “manual review” rules (CLI vs detector)

**Where:** `handwriting_detector.py` 1397–1408 vs `main.py` 391–397

```391:397:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\main.py
    manual_review = result.get(
        "manual_review",
        (
        confidence < 0.52 or
        label == "uncertain" or
        signals_fired < 2
        )
    )
```

**What happens:** If `manual_review` is missing, CLI recomputes with a **different** rule than the detector (which also checks `review_reasons` list). API uses detector value via `fast_api.py` 335–337.

**Bigger picture:** Same document gets different review flags in CLI vs API → **unreliable QA workflows** and wrong `logger.log_processing(manual_review=...)`.

---

#### 7. OCR `success` flag ignored in aggregation

**Where:** `model.py` 101–104, 148–152; `fast_api.py` 171–188, 325–331

**What happens:** `run_fallback_ocr` can return low-quality text with `success` unset/implied; `avg_confidence` still averaged; pipeline status `"completed"`.

**Bigger picture:** Dashboards show acceptable average confidence while pages failed thresholds → **false sense of accuracy** for compliance/ESG reporting.

---

#### 8. Weak OCR quality heuristic

**Where:** `model.py` 32–38, 105–109

- `quality_score` = share of alphanumeric characters (punctuation-heavy invoices score poorly).
- `is_valid_ocr_result`: min 5 characters, confidence ≥ 0.35, quality ≥ 0.45 (not calibrated to your domain).

**Bigger picture:** Valid documents rejected or invalid ones accepted; fallback picks “best bad” OCR and still maps.

---

#### 9. CLI maps **per page**; API maps **once per document**

**Where:** `main.py` 594 (inside page loop) vs `fast_api.py` 299–303

**Bigger picture:** CLI burns Gemini calls, overwrites `outputs/mapped_output.json` each page, and mixes partial mappings. **Inconsistent accuracy and cost** between entry points.

---

#### 10. Debug panel mislabels binary step

**Where:** `main.py` 612–616

```612:616:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\main.py
        panel = build_debug_panel(
            original=preprocess_result["original_gray"],
            enhanced=preprocess_result["processed"],
            binary=preprocess_result["processed"],
            final=preprocess_result["final"],
```

**Bigger picture:** Operators tuning preprocessing trust the wrong visual for “BINARY” → **wrong manual decisions** on threshold/skew fixes (indirect accuracy harm).

---

### Medium — engineering / operational risk

| Issue | Location | Bigger-picture effect |
|--------|----------|------------------------|
| PaddleOCR disabled, single engine | `model.py` 15–24, 115 | No real fallback; outage = empty OCR |
| `preprocess_document` imported in `main.py` but unused | `main.py` 10 | Confusion about which preprocessing path runs |
| In-memory `_job_store` | `fast_api.py` 66 | No durable accuracy audit trail across restarts |
| Gemini JSON parse failure returns `None` | `mapping.py` 192–204 | “Completed” pipeline with no structured output |
| `remove_empty_fields` drops nulls | `mapping.py` 68–116 | Can't distinguish “not found” vs “field omitted” in QA |
| Booster duplicate `BOILERPLATE` in `main.py` 17–103 | Drift from `boilerplate.json` | Schema mismatch with Gemini prompt |

---

## Plan to correct accuracy logic

### Phase 0 — Align on target behavior (1–2 days)

Define a single **Document Accuracy Decision** object per file/page:

```text
inputs:  pdf_routing, preprocess metrics, ocr {confidence, quality_score, warning},
         handwriting {label, manual_review}
outputs: overall_status ∈ {auto_accept, review, reject}
         reasons[], recommended_action (map | skip_map | use_native_text)
```

Document thresholds with stakeholders (ESG fields tolerance, min confidence for auto-map).

---

### Phase 1 — Fix correctness bugs (week 1)

1. **Text path:** If `routing_action == extract_text_direct`, build page text from `extracted_text`; skip OCR for those pages (or skip OCR entirely for file).
2. **Hybrid path:** For `extract_tables_then_ocr`, use lazy render (only pages without text) — delete duplicate `_route_table_heavy`; keep one implementation.
3. **Wire mapping input:** `_collect_ocr_text()` + append native PDF text with page labels; pass `pdf_intelligence` into pipeline.
4. **Fix `main.py` boilerplate path** and map **once per document** after all pages (match API).
5. **Remove duplicate `classify_pdf_type`**; keep BUG-13 ordering (text_only before table_heavy).

**Acceptance:** Digital PDF test file → mapping uses pdfplumber text; OCR not called; confidence N/A or 1.0 for native text.

---

### Phase 2 — Unified quality gate (week 2)

1. Add `root/accuracy.py` (or similar) with `evaluate_page()` / `evaluate_document()`.
2. Rules (example):
   - `reject_map` if `ocr.warning == "low-quality"` OR `ocr.confidence < T` OR `handwriting.manual_review`.
   - `prefer_native` if native text length &gt; OCR length × ratio on same page.
3. **API:** `mapping.status = "skipped"` / `"review_required"` with reasons; never call Gemini on `reject_map`.
4. **CLI:** Same gate before `map_ocr_result`.
5. Log **gated** decisions in `logger.log_processing(extra={...})`.

**Acceptance:** Low-confidence OCR → no Gemini call; response includes explicit `review_reasons`.

---

### Phase 3 — Improve signal quality (week 3–4)

1. **OCR:** Run on `enhanced_gray` and/or `final` with A/B flag; pick result by combined score (not only engine confidence).
2. **OCR validation:** Domain-aware checks (digit density for utility bills, min tokens per page).
3. **Handwriting:** Expose same `manual_review` everywhere; remove CLI fallback override.
4. **Preprocessing:** Use real `binary` in debug panel; optional SSIM/edge ratio in `decision` (fields exist in `preprocessing.run_preprocessing` but empty in `model.process_loaded_file`).
5. **Re-enable Paddle** only after compatibility fix, or remove dead code paths.

**Acceptance:** Benchmark set (N docs) with before/after field-level accuracy or human review rate.

---

### Phase 4 — Observability and one-pager for stakeholders (ongoing)

1. Per-job report: `% pages native vs OCR`, `% manual_review`, `% mapping skipped`.
2. Golden-file regression tests for routing + gating.
3. Publish the **one-pager** (this document, shortened) for product/compliance.

---

## One-pager (executive — paste into doc)

**Project:** ESG OCR Engine — document intake, OCR, handwriting check, Gemini JSON mapping.

**Current state:** Multi-stage pipeline with good *detection* building blocks, but **accuracy logic is not connected end-to-end**. PDF “text-only” routing does not supply text to OCR/mapping; quality thresholds do not block mapping; CLI and API behave differently.

**Top risks:** (1) Wrong structured data from Gemini on bad OCR, (2) digital PDFs degraded by unnecessary OCR, (3) table-heavy PDFs over-rendered hurting performance and text quality, (4) CLI mapping path broken on non-Linux paths.

**Recommended direction:** Introduce a single **document-level accuracy gate** that chooses native text vs OCR, blocks mapping when confidence is low, and aligns CLI/API. Fix PDF text bypass and duplicate routing code first — highest ROI for real accuracy.

**Success metrics:** Reduced manual review rate on golden set; mapping skip when OCR below threshold; field-level match rate vs ground truth; zero Gemini calls on `extract_text_direct` PDFs.

---

## Summary table — errors → symptom → business impact

| # | Error | Symptom | Business impact |
|---|--------|---------|-----------------|
| 1 | Native PDF text unused | OCR on clean PDFs | Wrong numbers in ESG records |
| 2 | Mapping ignores `extracted_text` | Same as above | Failed automation value |
| 3 | Hardcoded boilerplate in CLI | No JSON on Windows | Broken local/ops workflow |
| 4 | No map quality gate | JSON from garbage OCR | Compliance / audit risk |
| 5 | Duplicate routing functions | Slow, wrong page render | Cost + errors on large PDFs |
| 6 | Inconsistent manual_review | CLI ≠ API | QA chaos |
| 7 | Ignore OCR `warning` | Status “completed” | False confidence in reporting |
| 8 | Weak quality_score | Bad accept/reject | Unstable pipeline |
| 9 | Per-page CLI mapping | Overwritten output | Inconsistent extracts |
| 10 | Wrong debug binary panel | Mis-tuned preprocessing | Slower accuracy improvements |

---

I can turn this into a literal one-page `.md` or `.docx` in the repo, or start implementing Phase 1 fixes (text bypass + boilerplate path + dedupe `pdf_analyzer`) if you want that next.

---

**User**

i still don't understand what is the problem with hardcoding i mean we need some keywords 

---

**Cursor**

Good question — there are two different kinds of “hardcoding,” and only one of them is the problem.

## What is **not** the problem: keywords / rules

Things like:

- Field names in `boilerplate.json` (`gcv`, `invoice_number`, `consumption`, …)
- Prompt text in `mapping.py` (“map OCR into schema, don’t hallucinate”)
- Thresholds in `model.py` (confidence ≥ 0.35) or `handwriting_detector.py`

Those are **intentional configuration**. You *want* fixed keywords/schema so Gemini knows what to fill. That is normal and correct.

---

## What **is** the problem: a fixed **file path** on someone else’s PC

In `main.py`, mapping is told to load the schema from this path:

```598:599:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\main.py
            boilerplate_json_path=
                "/home/aditya/AI-OCR/boilerplate.json",
```

That is not a keyword. It is a **full path on Linux** (`/home/aditya/...`) from another machine/user.

On your machine the project lives here:

`c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\boilerplate.json`

So when the CLI runs `map_ocr_result()`, Python tries to open a file that **does not exist** on your PC. Mapping then fails or is skipped, even though OCR worked.

**Analogy:**  
Keywords = the **form template** (what fields to fill).  
Hardcoded path = “the form is in Aditya’s drawer in Mumbai” while you’re sitting in Windows on OneDrive.

---

## How the API does it correctly

`fast_api.py` builds the path relative to the project:

```42:42:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\root\fast_api.py
BOILERPLATE_PATH = PROJECT_ROOT / "boilerplate.json"
```

So the API finds `boilerplate.json` next to your code. The CLI does not — that’s the inconsistency.

---

## Bigger picture (why it matters for “accuracy”)

Accuracy isn’t only OCR reading text correctly. It’s also:

1. OCR extracts text  
2. That text is mapped into the JSON schema using `boilerplate.json` + Gemini  

If step 2 can’t find the schema file, you get **no structured output** (or errors), even with perfect OCR. That looks like “the pipeline is inaccurate” when the real issue is **wrong file location**, not missing keywords.

---

## What you should do instead of a fixed `/home/...` path

Use something like:

```python
from pathlib import Path
BOILERPLATE_PATH = Path(__file__).resolve().parent / "boilerplate.json"
```

Same idea as the API: “load the boilerplate **from this project folder**,” wherever the project is installed.

---

**Short answer:** You still need keywords/schema in `boilerplate.json` and in the Gemini prompt. The bug is only hardcoding **where that file lives on disk** as another developer’s absolute path, not hardcoding the field names themselves.

If you want, I can patch `main.py` to use the project-local `boilerplate.json` so CLI and API behave the same.

---

**User**

Big-picture gap: PDF intelligence and OCR quality scores are computed but rarely used to change behavior. Mapping and “success” responses can proceed on weak OCR, which drives wrong structured data (the highest business risk), not just bad previews.

how can we resolve it

---

**Cursor**

# How to resolve the “computed but unused” accuracy gap

The fix is not more metrics — it is a **single decision layer** that runs **after** PDF intelligence + OCR + handwriting, and **before** Gemini mapping and “completed” responses.

```mermaid
flowchart LR
    A[Load + PDF intel] --> B[Get text per page]
    B --> C[OCR only if needed]
    C --> D[accuracy.evaluate]
    D -->|auto_accept| E[Gemini mapping]
    D -->|review| F[Return text + flags, skip map]
    D -->|reject| G[Fail / no map]
```

---

## 1. Add one module: document-level accuracy gate

Create something like `root/accuracy.py` with:

- `evaluate_page(page, pdf_intel)` → per-page status + reasons  
- `evaluate_document(pages, pdf_intel)` → file-level status (worst page wins, or configurable)

**Inputs you already have:**

| Source | Fields |
|--------|--------|
| PDF | `metadata["pdf_routing_action"]`, `pdf_intelligence["extracted_text"]` |
| OCR | `confidence`, `quality_score`, `warning`, `error`, `text` |
| Handwriting | `manual_review`, `label`, `confidence` |
| Preprocess | `blur_score`, `metrics` |

**Outputs (simple contract):**

```python
{
  "status": "auto_accept" | "review" | "reject",
  "mapping_allowed": True | False,
  "text_source": "native_pdf" | "ocr" | "none",
  "reasons": ["ocr_low_confidence", "handwriting_manual_review", ...],
}
```

Everything downstream (API, CLI, logs) uses this — not ad‑hoc checks scattered in `main.py` / `fast_api.py`.

---

## 2. Use PDF intelligence to **choose text**, not only log it

Today: classify PDF → still OCR everything → mapping only sees OCR.

**Resolve by page:**

| `routing_action` | Text for mapping |
|------------------|------------------|
| `extract_text_direct` | `pdf_intelligence` / `extracted_text["page_N"]` — **no OCR** |
| `render_pages_then_ocr` | OCR on rendered image |
| `extract_tables_then_ocr` | Native text where `has_text`; OCR only for pages without text |
| `extract_embedded_files` | Handle attachments separately; don’t map until extracted |

**Where to wire:**

- `data_loading.py` — return `native_text_by_page` alongside `images` (or empty images for text-only PDFs).  
- `model.py` — `process_loaded_file()`: if native text exists for a page, skip `process_document_ocr()` and set `ocr` to `{ "text": native, "confidence": 1.0, "model": "pdfplumber", "source": "native" }`.  
- `fast_api.py` `_collect_ocr_text()` — include native text with `PAGE N:` headers (same as OCR chunks).

That alone removes a large chunk of “weak OCR on good PDFs.”

---

## 3. Gate mapping on quality (stop wrong JSON)

In `_run_mapping()` (`fast_api.py`) and the CLI equivalent:

```python
doc_eval = evaluate_document(pages, pdf_intel)

if not doc_eval["mapping_allowed"]:
    return {
        "status": "skipped",
        "reason": "quality_gate",
        "review_reasons": doc_eval["reasons"],
        "output_path": None,
        "data": None,
    }
# only then call run_mapping_pipeline(...)
```

**Example rules (tune with your team):**

```python
# Reject mapping (reject or review — your choice)
if not page_text or len(page_text.strip()) < 20:
    reasons.append("insufficient_text")

if ocr.get("warning") == "low-quality":
    reasons.append("ocr_low_quality")

if (ocr.get("confidence") or 0) < 0.55:  # stricter than model's 0.35
    reasons.append("ocr_low_confidence")

if (ocr.get("quality_score") or 0) < 0.50:
    reasons.append("ocr_low_quality_score")

if handwriting.get("manual_review"):
    reasons.append("handwriting_review")

if preprocess_metrics.get("blur_score", 999) < 80:
    reasons.append("image_too_blurry")

# Document status
if any(r.startswith("ocr_") for r in reasons) and avg_conf < 0.5:
    status = "review"; mapping_allowed = False
elif "insufficient_text" in reasons:
    status = "reject"; mapping_allowed = False
else:
    status = "auto_accept"; mapping_allowed = True
```

**API response:** don’t use `"status": "completed"` alone. Add:

```json
"accuracy": {
  "document_status": "review",
  "mapping_allowed": false,
  "reasons": ["ocr_low_confidence", "handwriting_review"]
}
```

**Business effect:** bad OCR still returns raw text for humans, but **Gemini never invents** invoice/GCV/quantity fields.

---

## 4. Change “success” to mean “safe to automate”

In `fast_api.py` `_run_pipeline()` and `main.py` summary:

| Today | Better |
|--------|--------|
| `status: "completed"` always | `processing_status: "completed"` + `automation_status: "auto_accept" \| "review" \| "rejected"` |
| `avg_confidence` only | `avg_confidence` + `mapping_status` + `accuracy.reasons` |
| Log `ocr_confidence` only | Log `mapping_skipped`, `gate_reasons`, `text_source` |

`logger.log_processing(..., extra={"accuracy": doc_eval})` so ops can audit why mapping was skipped.

---

## 5. Align CLI and API (same gate, same paths)

- **CLI `main.py`:** map **once** after all pages; use `PROJECT_ROOT / "boilerplate.json"`; call same `evaluate_document()` before `map_ocr_result()`.  
- Remove per-page mapping in the loop.  
- Respect `ocr["warning"]` and handwriting `manual_review` from the detector only (drop the duplicate fallback in `print_handwriting_analysis`).

---

## 6. Optional but high value: second check after Gemini

Lightweight validation before saving mapped JSON:

- Required fields for doc type still null → `mapping_status: "incomplete"`.  
- Numeric fields parse as numbers; units present when value present.  
- If many fields filled but OCR was `review` → force `manual_review: true` on output.

That catches hallucinations even when the gate was borderline.

---

## Implementation order (practical)

| Step | Effort | Impact |
|------|--------|--------|
| 1. `root/accuracy.py` + gate in `_run_mapping` / API response | 1–2 days | Stops bad JSON immediately |
| 2. Native PDF text path in `process_loaded_file` + `_collect_ocr_text` | 2–3 days | Fixes digital PDF accuracy |
| 3. CLI alignment (boilerplate path, map once, same gate) | 0.5 day | Same behavior everywhere |
| 4. Dedupe `pdf_analyzer` routing; lazy render for table-heavy | 1 day | Performance + fewer bad OCR pages |
| 5. Threshold tuning on a golden set of ~20 docs | ongoing | Calibrate 0.55 vs 0.35 etc. |

---

## What “resolved” looks like

1. **Text-only PDF** → pdfplumber text → gate passes → Gemini maps; OCR never runs.  
2. **Blurry scan, OCR confidence 0.28, warning low-quality** → pipeline finishes, `mapping.status: "skipped"`, `accuracy: review`, raw text returned.  
3. **Handwritten form** → `manual_review: true` → mapping skipped unless you later add a handwritten-specific model/threshold.  
4. **Dashboard** → count `auto_accept` vs `review` vs `mapping_skipped`, not just `completed`.

---

## Minimal code touch list

- **New:** `root/accuracy.py`  
- **Edit:** `root/model.py` (`process_loaded_file`)  
- **Edit:** `root/data_loading.py` (pass through native text)  
- **Edit:** `root/fast_api.py` (`_run_pipeline`, `_run_mapping`, response shape)  
- **Edit:** `main.py` (gate + map once + boilerplate path)  
- **Edit:** `root/logger.py` (optional `extra` fields — already supported)

If you want this implemented in the repo, say whether you prefer **strict** (never map on `review`) or **soft** (map but flag `manual_review: true` on output) — that one product choice drives the default thresholds.

---

**User**

i don't understand point 5 Duplicate classify_pdf_type and _route_table_heavy (dead + wrong winner)

---

**Cursor**

Showing the duplicate definitions in the file so we can explain how Python picks which one runs.


# Point 5 explained simply: duplicate functions

This is **not** about keywords or config. It means the **same function name is written twice in one file**, and Python only keeps the **last** one.

Think of it like two recipes with the same title in one cookbook — you only follow the one at the bottom.

---

## How Python handles it

When `pdf_analyzer.py` loads:

1. Python reads line 161 → creates `classify_pdf_type` (version A)
2. Later reads line 304 → **replaces** it with version B  
3. Reads line 390 → creates `_route_table_heavy` (smart version)
4. Later reads line 577 → **replaces** it with the old version  

**Only the last definition runs.** The earlier ones are **dead code** — still in the file, never executed.

`process_pdf_smart()` at line 624 calls `classify_pdf_type()` and line 636 calls `_route_table_heavy()` — it always gets whatever was defined **last**.

---

## Part A: `classify_pdf_type` (two copies)

| | **First copy (line 161)** — dead | **Second copy (line 304)** — **this one runs** |
|---|----------------------------------|--------------------------------------------------|
| Rule order | 1. embedded → 2. **table_heavy** → 3. **text_only** | 1. embedded → 2. **text_only** → 3. **table_heavy** |
| Intent | Original logic | BUG-13 fix: text PDFs with tables should be `text_only`, not `table_heavy` |

**Example PDF:** 90% pages have extractable text, 60% also have tables (typical utility bill).

- **Old order (line 161):** hits `table_heavy` first → `extract_tables_then_ocr` → heavy OCR path  
- **Fixed order (line 304):** hits `text_only` first → `extract_text_direct` → use native text  

**For this function, the fix actually wins** (second copy is the good one). The problem is mostly **confusion**: anyone reading from the top sees the wrong rules and thinks that’s what runs.

---

## Part B: `_route_table_heavy` (two copies) — **wrong winner**

This is the serious one.

### Smart version (line 390) — **dead, never runs**

```390:417:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\root\pdf_analyzer.py
def _route_table_heavy(pdf_path: str, analysis: dict, classification: dict) -> dict:
    """
    FIX BUG-14: Only render pages WITHOUT extractable text.
    ...
    """
    text_data = extract_text_from_pdf(pdf_path)
    tables    = extract_tables_from_pdf(pdf_path)

    # Identify pages that have no text — these need OCR via rendering
    no_text_pages = {
        p["page_num"] for p in analysis["pages"] if not p["has_text"]
    }

    rendered = []
    if no_text_pages:
        with fitz.open(str(pdf_path)) as fitz_doc:
            for page_num in sorted(no_text_pages):
                ...
                bgr = _render_page_to_bgr(fitz_page, dpi=300)
                rendered.append({...})
```

Only pages **without** text get turned into images for OCR.

### Old version (line 577) — **this one runs**

```577:580:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\root\pdf_analyzer.py
def _route_table_heavy(pdf_path: str, analysis: dict, classification: dict) -> dict:
    text_data = extract_text_from_pdf(pdf_path)
    tables    = extract_tables_from_pdf(pdf_path)
    rendered  = extract_images_from_pdf(pdf_path, dpi=300)
```

`extract_images_from_pdf()` renders **every page** at 300 DPI, even when text was already extracted.

So someone added the BUG-14 fix at line 390 but **did not delete** the old function at line 577. The old one overwrote the fix.

---

## What that causes in practice

**Scenario:** 100-page table-heavy report, 80 pages have selectable text, 20 are scanned images.

| What was intended (line 390) | What actually happens (line 577) |
|------------------------------|----------------------------------|
| Extract text + tables from PDF | Same |
| Render **20** image-only pages | Render **all 100** pages |
| Fast, less memory | Slow, high memory |
| OCR only on 20 bad pages | OCR on everything (via fallback in `data_loading`) |
| Better accuracy on text pages | Text re-OCR’d → typos, wrong numbers |

**Bigger picture:** The codebase *looks* optimized (comments say “FIX BUG-14”), but runtime behavior is still the old, wasteful path. That hurts **accuracy** (unnecessary OCR on good pages) and **performance** (100× render instead of 20×).

---

## Visual summary

```text
pdf_analyzer.py (simplified)

  classify_pdf_type  ← version 1 (lines 161–247)     ❌ DEAD
  ...
  classify_pdf_type  ← version 2 (lines 304–385)     ✅ RUNS (good)

  _route_table_heavy ← smart version (lines 390–428) ❌ DEAD (good fix!)
  ...
  _route_table_heavy ← old version (lines 577–591)  ✅ RUNS (bad)
```

---

## How to fix it (for your plan doc)

1. **Delete** the first `classify_pdf_type` (lines 161–247) — keep only the BUG-13 version at 304.  
2. **Delete** the second `_route_table_heavy` (lines 577–591) — keep only the BUG-14 version at 390.  
3. **One function name = one definition** in the file.  
4. Add a quick test: table-heavy PDF with mixed text/image pages → assert `len(rendered_images)` equals count of pages with `has_text == False`, not total page count.

---

## One-line takeaway

**Duplicate functions aren’t two features — they’re a merge mistake.** Python silently uses the **last** copy, so the smart `_route_table_heavy` fix is ignored and the system still OCRs every page on table-heavy PDFs.

If you want, I can remove the dead copies in `pdf_analyzer.py` so behavior matches the BUG-13/BUG-14 comments.

---

**User**

8. Weak OCR quality heuristic
Where: model.py 32–38, 105–109

quality_score = share of alphanumeric characters (punctuation-heavy invoices score poorly).
is_valid_ocr_result: min 5 characters, confidence ≥ 0.35, quality ≥ 0.45 (not calibrated to your domain).

i don't understand what is quality score based on 

---

**Cursor**

# What `quality_score` is based on

It is **not** a score from EasyOCR or PaddleOCR. The OCR engine gives **`confidence`**; your code computes **`quality_score`** separately from the **text string** after OCR finishes.

---

## The exact formula

```32:38:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\root\model.py
def estimate_text_quality(text):
    """Return ratio of alphanumeric characters to total"""
    if not text:
        return 0.0
    total = len(text)
    alpha = sum(c.isalnum() for c in text)
    return round(alpha / max(total, 1), 4)
```

In plain language:

**quality_score = (number of letters and digits) ÷ (total characters in the string)**

- Letters A–Z, a–z and digits 0–9 count as “good” (`isalnum()`).
- Spaces, punctuation, symbols do **not** count as alphanumeric but **do** count in the total length.

So it measures: *“How much of this text looks like normal words/numbers vs symbols and spacing?”*

---

## Examples

| OCR text | Alphanumeric | Total chars | quality_score |
|----------|--------------|-------------|---------------|
| `Invoice123 Total500` | 19 | 19 | **1.0** (100%) |
| `Invoice 123, Total: ₹500.00` | 18 | ~27 | **~0.67** |
| `!!! @@@ ###` | 0 | ~11 | **0.0** |
| `GCV 4500 kcal/kg Ash 12%` | 22 | ~26 | **~0.85** |

A normal invoice with lots of `:`, `,`, `.`, `%`, `/`, `-` will often score **below 0.45** even when OCR is correct.

---

## Where it is used

After EasyOCR returns text, `run_easyocr()` sets both fields:

```97:99:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\root\model.py
    text = clean_ocr_text(" ".join(lines))
    conf = float(np.mean(confs)) if confs else 0.0
    return {"success": True, "model": "easyocr", "text": text, "confidence": round(conf,4), "quality_score": estimate_text_quality(text), ...
```

Then `is_valid_ocr_result()` decides if OCR is “good enough”:

```101:110:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\root\model.py
def is_valid_ocr_result(res):
    """Return True if OCR result meets quality thresholds"""
    ...
    if len(res.get("text","")) < 5:
        return False
    if res.get("confidence",0.0) < 0.35:
        return False
    if res.get("quality_score",0.0) < 0.45:
        return False
    return True
```

All three must pass:

1. At least **5 characters** of text  
2. **`confidence` ≥ 0.35** (average from EasyOCR per word/line)  
3. **`quality_score` ≥ 0.45** (alphanumeric ratio)

---

## `confidence` vs `quality_score`

| | **confidence** | **quality_score** |
|---|----------------|-------------------|
| **Source** | EasyOCR (per detected box, then averaged) | Your code (`estimate_text_quality`) |
| **Meaning** | “How sure is the model about each word?” | “How letter/digit-heavy is the final string?” |
| **Good when** | Clear scan, readable font | Plain prose like `HelloWorld123` |
| **Misleading when** | Model overconfident on garbage | Invoices, tables, dates, currency (`₹`, `%`, `:`, `/`) |

They measure **different things**. A perfect invoice OCR can have high **confidence** but low **quality_score** because of punctuation and formatting.

---

## Why we called it “weak” for your use case

Your documents are **industrial/ESG/utility** style: numbers, units, tables, symbols.

- `4500 kcal/kg` → spaces and `/` lower the ratio  
- `Billing Period: 01/04/2025 - 30/04/2025` → many non-alphanumeric chars  
- Table-like output with pipes or extra spaces also lowers the score  

So the heuristic can:

- **Reject good OCR** (false negative) → pipeline falls back to “low-quality” path  
- **Accept bad OCR** if output is long alphanumeric gibberish with decent confidence (false positive)

It does **not** check:

- Whether numbers match expected patterns (GSTIN, dates, kWh)  
- Dictionary / keyword hits from your boilerplate  
- Comparison to native PDF text  
- Per-field correctness  

---

## One-line summary

**`quality_score` = fraction of the OCR text that is letters or digits.** It is a crude “symbol density” check, not a real accuracy or domain-quality measure — which is why punctuation-heavy invoices often score poorly even when OCR is fine.

If you want a better score later, examples would be: keyword hits (`invoice`, `GCV`, `kWh`), digit ratio for utility bills, or compare OCR text to pdfplumber text when both exist.

---

**User**

so what can we do to make it better

---

**Cursor**

# Making OCR quality scoring better

Right now `quality_score` only asks: *“Is the text mostly letters and digits?”* That’s too crude for invoices and ESG docs. You can improve it in layers — from quick wins to a proper accuracy gate.

---

## 1. Short term — replace the single heuristic (1–2 days)

Keep **`confidence`** from EasyOCR, but replace `estimate_text_quality()` with a **composite score** built from several cheap checks on the text itself.

### Suggested signals (industrial / invoice friendly)

| Signal | What it checks | Why it helps |
|--------|----------------|--------------|
| **Length** | e.g. ≥ 50 chars for a full page | Rejects empty/garbage |
| **Word count** | ≥ 8 tokens | Catches `"abc12"` passing length |
| **Digit ratio** | digits / total chars (not alnum) | Bills have numbers; target ~0.15–0.45 for many utility docs |
| **Letter ratio** | letters / total chars | Some letters expected |
| **Garbage ratio** | share of `!@#$%^&*()` repeated chars | Catches OCR noise |
| **Min confidence** | EasyOCR average | Keep existing engine signal |
| **Line count** | from EasyOCR boxes | Empty or 1-line on a full page → suspicious |

### Example logic (concept)

```python
def estimate_text_quality(text, ocr_meta=None):
    if not text or len(text.strip()) < 20:
        return 0.0

    scores = []
    scores.append(min(len(text) / 200, 1.0))           # length
    scores.append(min(len(text.split()) / 15, 1.0))    # words

    digits = sum(c.isdigit() for c in text) / len(text)
    letters = sum(c.isalpha() for c in text) / len(text)
    scores.append(1.0 if 0.05 <= digits <= 0.55 else 0.3)  # domain-tuned band
    scores.append(1.0 if letters >= 0.25 else 0.4)

    # optional: penalize too many non-printable / replacement chars
    bad = text.count("�") + text.count("???")
    scores.append(0.0 if bad > 2 else 1.0)

    return round(sum(scores) / len(scores), 4)
```

**Action:** Tune the digit/letter bands on **10–20 real samples** from your project (utility bills, coal reports, etc.).

---

## 2. Medium term — domain-aware checks (best ROI for ESG)

Your `boilerplate.json` already defines what you care about. Use that as a **quality template**, not only for Gemini mapping.

### Keyword / pattern presence

After OCR, score whether the text *looks like* the expected document:

- **Keywords:** `invoice`, `kWh`, `GCV`, `consumption`, `GSTIN`, `billing period`, etc.
- **Patterns (regex):**
  - GSTIN: `\d{2}[A-Z]{5}\d{4}[A-Z]\d[Z][A-Z0-9]`
  - Dates: `\d{1,2}[/-]\d{1,2}[/-]\d{2,4}`
  - Amounts: `\d+[\.,]\d{2}`
  - Units: `kWh`, `MT`, `kcal/kg`, `%`

```python
def domain_relevance_score(text):
    hits = 0
    checks = [r"kwh", r"gcv", r"invoice", r"gstin", r"\d+\.\d{2}", ...]
    for pat in checks:
        if re.search(pat, text, re.I):
            hits += 1
    return hits / len(checks)  # 0.0 to 1.0
```

**Better `quality_score`:**

```text
final_quality = 0.4 * engine_confidence
              + 0.3 * text_structure_score
              + 0.3 * domain_relevance_score
```

Good OCR on a utility bill should score high even with lots of `:`, `/`, `%`.

---

## 3. High impact — compare OCR to native PDF text when possible

When PDF intelligence says a page has extractable text:

1. Get **native text** from pdfplumber (`extracted_text["page_N"]`).
2. Get **OCR text** from EasyOCR.
3. Compare with something simple:
   - **Token overlap** (Jaccard on words), or
   - **Character similarity** (e.g. `difflib.SequenceMatcher`), or
   - **Length ratio** `min(len(a),len(b)) / max(len(a),len(b))`

| Similarity | Meaning |
|------------|---------|
| High (e.g. > 0.85) | OCR trustworthy |
| Low | Prefer native text; flag page for review |
| Native exists, OCR empty | Use native only |

This is much closer to **real accuracy** than alphanumeric ratio.

---

## 4. Use quality to **change behavior** (not only score)

Scoring only helps if it gates the pipeline (from our earlier discussion):

```text
if final_quality < 0.55 OR ocr.warning == "low-quality":
    → mapping_allowed = False
    → return raw text + review_reasons
else:
    → allow Gemini mapping
```

Also:

- Prefer **native PDF text** when `routing_action == extract_text_direct`.
- For table-heavy PDFs, use extracted tables + text; OCR only pages without text.

---

## 5. Calibrate thresholds on a golden set

Pick **~20 documents** with human-verified correct fields.

For each, record:

- EasyOCR `confidence`
- Old `quality_score`
- New composite score
- Whether mapping should have been allowed

Plot or tabulate false accepts vs false rejects, then set thresholds (e.g. `mapping` only if composite ≥ **0.60**).

Without this step, any number (0.35, 0.45, 0.55) is a guess.

---

## 6. Optional upgrades (later)

| Upgrade | Benefit |
|---------|---------|
| Run OCR on **enhanced_gray** and **final**; pick best composite | Better text on hard scans |
| Per-page min confidence (not only average) | One bad region fails the page |
| Second engine (Paddle) when composite is borderline | Real fallback |
| Post-Gemini validation (required fields, numeric parse) | Catch hallucinations |
| Log scores to `outputs/logs` for tuning | Data-driven improvement |

---

## Practical roadmap

| Phase | What to do | Outcome |
|-------|------------|---------|
| **Week 1** | Replace `estimate_text_quality`; add `domain_relevance_score`; gate mapping | Fewer bad JSON outputs |
| **Week 2** | Native vs OCR comparison on PDFs; fix text bypass | Digital PDFs stop failing quality checks |
| **Week 3** | Golden set + threshold tuning | Calibrated, defensible cutoffs |
| **Ongoing** | Log false accepts/rejects; adjust patterns | Accuracy improves with real docs |

---

## What “better” looks like

**Before:** Invoice with `Total: ₹12,345.67` → low alnum ratio → marked low quality → still mapped by Gemini.

**After:** High domain score (amount + keywords) + good confidence → **auto_accept**.  
Or: OCR garbage, no keywords, low similarity to native text → **review**, mapping skipped, human gets raw text.

---

## Minimal code changes (where to put it)

1. **`root/model.py`** — new `estimate_text_quality()` + pass EasyOCR line confidences (min/avg).
2. **`root/accuracy.py`** (new) — composite score + `mapping_allowed` + reasons.
3. **`root/fast_api.py` / `main.py`** — call gate before mapping.
4. **`config/quality_patterns.json`** (optional) — keywords/regex per doc type so you’re not hardcoding paths, only **domain rules** (which is fine).

If you want this implemented in the repo, a sensible first step is: **composite score + domain keywords from boilerplate fields + mapping gate** — that gives the biggest improvement without retraining any model.

---

**User**

write down all the mistakes and proposed solution to increase accuracy logic in a document 

---

**Cursor**

Creating a consolidated accuracy review document from our analysis.


---

**User**

give me a latex code for the content written in that document

---

**Cursor**

Creating a complete LaTeX document that consolidates the mistakes and proposed accuracy improvements from our review.


Fixing a LaTeX typo in the document.


The full LaTeX source is saved at:

**`c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\docs\OCR_Accuracy_Review.tex`**

### Compile to PDF

```bash
cd "c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\docs"
pdflatex OCR_Accuracy_Review.tex
pdflatex OCR_Accuracy_Review.tex
```

(Run twice for the table of contents.)

Or use **Overleaf**: create a new project → upload `OCR_Accuracy_Review.tex` → Recompile.

---

### Document structure

| Section | Content |
|---------|---------|
| **Executive Summary** | One-pager, core gap, top risks |
| **Architecture** | Pipeline overview |
| **M1–M10** | All mistakes with location, problem, impact, fix |
| **Medium issues** | PaddleOCR, job store, Gemini parse, etc. |
| **Accuracy gate** | Proposed `root/accuracy.py` design + rules |
| **Quality scoring** | Current vs composite score formula |
| **Roadmap** | Phases 0–4 with acceptance criteria |
| **Summary matrix** | Mistake → symptom → impact table |
| **Success metrics** | How to measure improvement |
| **Files to modify** | Touch list for implementation |

---

### Packages used

`geometry`, `hyperref`, `booktabs`, `longtable`, `listings`, `enumitem`, `fancyhdr`, `xcolor`

If you want a shorter version (e.g. 2-page executive brief only) or a different template (IEEE, company letterhead), say which format and I can adapt the `.tex` file.

---

**User**

where is the accuracy logic in which file is it and wher eis the hardcoded boilerplate ink

---

**Cursor**

# Where accuracy logic lives

There is **no single `accuracy.py` file** today. Accuracy-related logic is **spread across several files** — it is computed in places but not unified into one gate.

---

## Accuracy logic by file

| File | What it does (accuracy-related) | Key lines |
|------|----------------------------------|-----------|
| **`root/model.py`** | Main **OCR quality** logic | **32–38** `estimate_text_quality()` (alphanumeric ratio) |
| | | **101–111** `is_valid_ocr_result()` (min 5 chars, confidence ≥ 0.35, quality ≥ 0.45) |
| | | **113–154** `run_fallback_ocr()` — accepts/rejects OCR, sets `warning: "low-quality"` |
| **`root/handwriting_detector.py`** | **Handwritten vs printed** + manual review | **5–6** thresholds (`UNCERTAIN_THRESHOLD`, `MANUAL_REVIEW_CONFIDENCE`) |
| | | **997–1172** `_aggregate_votes()` — confidence scoring |
| | | **1397–1408** `manual_review` decision |
| | | **1244–1468** `detect_handwriting()` — main entry |
| **`root/preprocessing.py`** | **Image quality** metrics (blur( blur, noise, skew, shadow) | **55–164** estimation functions |
| | | **401–416** `validate_output()` — reject bad preprocessing |
| | | **420–508** `preprocess_document()` — full pipeline |
| **`root/pdf_analyzer.py`** | **PDF type / routing** (text vs scan vs tables) | **304–385** `classify_pdf_type()` |
| | | **617–653** `process_pdf_smart()` |
| **`root/fast_api.py`** | Aggregates scores for API response (does **not** gate mapping) | **171–188** `_ocr_stats()` — avg confidence |
| | | **131–145** exposes `ocr_confidence`, `ocr_quality_score`, `manual_review` |
| | | **335–337** logs if any page needs manual review |
| **`main.py`** | CLI printing + duplicate manual_review fallback | **391–397** recomputes `manual_review` if missing |
| **`root/mapping.py`** | Only checks text is **non-empty** before Gemini | **332–338** — **no** OCR quality gate |

**Important:** OCR quality in `model.py` only affects which OCR result is picked. It does **not** stop Gemini mapping or change API `status: "completed"`.

---

## Where the boilerplate lives

### 1. Hardcoded path (the bug) — **`main.py`**

```598:599:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\main.py
            boilerplate_json_path=
                "/home/aditya/AI-OCR/boilerplate.json",
```

This is the **wrong** hardcoded path (another machine). Used when you run the **CLI**.

---

### 2. Correct dynamic path — **`root/fast_api.py`**

```42:42:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\root\fast_api.py
BOILERPLATE_PATH = PROJECT_ROOT / "boilerplate.json"
```

Used when you run the **API** (line 253 passes it to mapping).

---

### 3. Actual schema file — project root

```
c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\boilerplate.json
```

This is the real JSON template (field names, null placeholders).

---

### 4. Duplicate in-memory copy — **`main.py`**

```17:103:c:\Users\Slim3\OneDrive\Desktop\OCR-Engine-main\main.py
BOILERPLATE = {
    "records": [
        {
            "FileName": None,
            ...
```

Large Python dict mirroring the schema — **not used for mapping** in the current flow (mapping uses the path passed to `map_ocr_result()`).

---

### 5. Mapping module — **`root/mapping.py`**

Does not hardcode a path. It receives `boilerplate_json_path` as an argument from whoever calls it (`main.py` or `fast_api.py`).

---

## Quick map

```text
Accuracy logic (scattered):
  OCR quality      → root/model.py
  Handwriting      → root/handwriting_detector.py
  Image quality    → root/preprocessing.py
  PDF routing      → root/pdf_analyzer.py
  Reporting only   → root/fast_api.py, root/logger.py
  (missing)        → root/accuracy.py  ← proposed, does NOT exist yet

Boilerplate:
  Schema file      → boilerplate.json (project root)
  Hardcoded path   → main.py line 599  ❌
  Correct path     → fast_api.py line 42  ✅
  Unused dict copy → main.py lines 17–103
```

If you want one place for accuracy going forward, that would be a new **`root/accuracy.py`** that reads scores from `model.py`, `handwriting_detector.py`, and `pdf_analyzer.py` and decides whether mapping is allowed.

