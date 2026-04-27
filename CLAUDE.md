# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Gradio web app that enhances images using Google Gemini AI. Users upload images, select enhancement prompts, and download results. Designed for academic publication image processing (noise removal, sharpening, deskewing). No Google Drive integration — local file upload/download only.

## Architecture

```
app.py                  # Gradio UI + all event handlers + orchestration
config.py               # Loads .env into module-level constants + prompt library
services/
  gemini_service.py     # Gemini API wrapper (single, batch, parallel enhancement)
statics/
  style.css             # Custom CSS theme
  theme.py              # Gradio theme builder
```

**Data flow**: User upload → temp dir (`/tmp/gemini_enhancer/`) → Gemini API → postprocess (grayscale only) → save to temp dir → display in Gallery → user exports via ZIP download. All temp files are deleted on app exit (`atexit` + `SIGTERM`).

## Detailed Module Descriptions

### `app.py` — Gradio UI & Orchestration (port 7860)

Three tabs: **Sequential** (parallel processing with configurable workers), **Single** (one image at a time), **Batch** (async submit via Gemini Batch API, retrieve later).

**Functions:**
- `get_gemini(api_key, model)` — creates GeminiService instance
- `build_prompt(base_prompt, deskew)` — appends deskew suffix if enabled and not already in prompt
- `validate_files(file_paths)` — checks file extensions and size (max 20MB)
- `on_preset_select(preset_name)` — fills prompt textbox from PROMPT_LIBRARY
- `clear_cache()` — deletes all files in PERSIST_DIR and BATCH_META_DIR
- `cleanup_on_exit()` — registered via `atexit` and `SIGTERM` to clean temp dirs on shutdown
- `process_single(api_key, image, prompt, grayscale, deskew, model)` — enhance one image, returns `(enhanced_path, original_path, status)`
- `process_sequential(api_key, images, prompt, grayscale, deskew, workers, model, progress)` — parallel enhance via `ThreadPoolExecutor`, returns `(gallery_paths, original_paths, summary)`
- `submit_batch_job(api_key, images, prompt, grayscale, deskew, model, progress)` — submits to Gemini Batch API, returns `(status, batch_id, batch_id)`
- `check_batch_status(api_key, batch_id, model)` — queries batch job status
- `retrieve_batch_results(api_key, batch_id, grayscale, model, progress)` — downloads completed batch results
- `export_all_batch()` — zips all `enhanced_*` files into `export_all.zip`

**UI controls (sidebar):** API key textbox, model selector dropdown, Clear Cache button.

**UI controls (per tab):** Prompt preset dropdown + editable prompt textbox, grayscale checkbox, deskew checkbox. Sequential tab has a workers slider (1–5). Batch tab has submit/check/retrieve sections.

### `config.py` — Environment Config + Prompt Library

Loads `.env` via `python-dotenv` at import time. Exposes:
- `GEMINI_MODEL` — default `"gemini-3.1-flash-image-preview"`
- `DEFAULT_PROMPT` — academic enhancement prompt string
- `OUTPUT_GRAYSCALE` — default `True`
- `PROMPT_LIBRARY` — dict of preset prompts: Academic Publication, Line Graph / Chart, Microscopy / Cell Photo, Old Document Scan, Photo Enhancement

### `services/gemini_service.py` — GeminiService class + helpers

**GeminiService:**
- `enhance_image(image_path, prompt)` — uploads file to Gemini, calls `generate_content` with `IMAGE+TEXT` modalities and `image_size="512"`, returns `(image_bytes, mime_type)` or `(None, None)`
- `submit_batch(image_paths, prompt, progress_callback)` — uploads images, builds JSONL (OpenAI format), creates Gemini batch job, saves metadata to `BATCH_META_DIR`, returns `batch_id`
- `check_batch(batch_id)` — queries batch job status, returns `{status, state_detail, error_message}`
- `retrieve_batch(batch_id, grayscale, progress_callback)` — loads metadata, verifies completion, downloads and parses results, applies postprocess, returns `(results, summary)`
- `_save_batch_meta(batch_id, uploaded_files, prompt)` — saves batch metadata JSON for later retrieval

**Standalone helpers:**
- `load_batch_meta(batch_id)` — reads batch metadata JSON, returns dict or None
- `_mime_to_ext(mime_type)` — maps `"image/png"` → `.png`, `"image/jpeg"` → `.jpg`, `"image/webp"` → `.webp`, default `.png`
- `postprocess_image(image_data, grayscale)` — optional grayscale conversion only (no resize), outputs PNG (grayscale) or JPEG (color)

## Key Behaviors

- **Sequential mode is parallel**: uses `ThreadPoolExecutor` with configurable workers (1–5). Each image gets its own Gemini API call with retry logic for 429 (rate limit), 503, 504 errors.
- **Batch mode is async submit-then-retrieve**: submit returns a batch ID immediately (no polling). User checks status later and retrieves results when done. Metadata is saved locally to map results back to filenames.
- **Temp files**: all processing uses `/tmp/gemini_enhancer/` (results) and `/tmp/gemini_enhancer_meta/` (batch metadata). Both are cleaned up on app exit via `atexit` and `SIGTERM` handler.
- **No resize**: output images keep full resolution from Gemini API (configured via `ImageConfig(image_size="512")`). `postprocess_image` only handles grayscale conversion.
- **Deskew**: appends a text instruction to the prompt rather than doing image-level rotation. Only appended if not already present in the prompt.
- **File validation**: checks file extensions and size (max 20MB) before processing.
- **Error handling**: catches 429 rate limits with exponential backoff, 503/504 server errors with retry, and displays per-image errors in status text.
- **Before/after comparison**: Single tab shows original and enhanced side-by-side. Sequential tab has separate Original and Enhanced galleries.

## Tech Stack

- **UI**: Gradio (`app.py`, port 7860)
- **AI**: `google-genai` SDK with Gemini (image output mode, `image_size="512"`)
- **Config**: `python-dotenv` via `.env`
- **Parallelism**: `concurrent.futures.ThreadPoolExecutor` for sequential mode

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in GEMINI_API_KEY
```

## Run

```bash
python app.py
```

Opens Gradio at http://localhost:7860.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (none) | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-3.1-flash-image-preview` | Gemini model name |
| `DEFAULT_PROMPT` | academic prompt | Default enhancement instructions |
| `OUTPUT_GRAYSCALE` | `true` | Convert output to grayscale |

## Key Files (not committed)

- `.env` — API keys and configuration
