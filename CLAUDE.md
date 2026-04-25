# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A local Gradio app that enhances images using Google Gemini. Downloads images from Google Drive, sends them to Gemini for AI enhancement, and uploads results back to Google Drive. Designed for academic publication image processing (noise removal, sharpening, deskewing).

## Architecture

```
app.py                  # Gradio UI + all event handlers + orchestration
config.py               # Loads .env into module-level constants
services/
  drive_service.py      # Google Drive API v3 wrapper (auth, CRUD)
  gemini_service.py     # Gemini API wrapper (single + sequential batch enhancement + postprocessing)
```

**Data flow**: Google Drive (input folder) → download to temp dir → Gemini API → postprocess (resize/grayscale) → save to temp dir → upload to Google Drive (output folder)

## Detailed Module Descriptions

### `app.py` — Gradio UI & Orchestration (port 7860)

Two tabs: **Single Image** (test a prompt on one image) and **Batch Process** (process all images in a folder sequentially).

**Functions:**
- `authenticate_drive()` — triggers OAuth flow, returns status string
- `load_folders()` — lists Drive folders, populates dropdown choices
- `list_images_in_folder(folder_id)` — lists images in a folder, populates image selector dropdown
- `build_prompt(base_prompt, deskew)` — appends deskew suffix if enabled and not already in prompt
- `process_single(input_folder, output_folder_id, selected_image, prompt, max_edge, grayscale, deskew)` — downloads one image from Drive → Gemini enhance → postprocess → save to `/tmp/gemini_enhancer/` → upload to Drive → returns file path for Gradio display
- `process_batch(input_folder, output_folder_id, prompt, max_edge, grayscale, deskew, progress)` — downloads all images → calls `gemini.batch_enhance()` (sequential, one API call per image) → postprocess each → save + upload each → returns gallery paths + summary
- `refresh_preview(input_folder, progress)` — downloads up to 20 images from Drive for preview gallery
- `export_single(image_path)` — returns file path for Gradio download button
- `export_all_batch()` — zips all `enhanced_*` files from `/tmp/gemini_enhancer/` into `export_all.zip`

**UI controls:** Input/Output folder ID textboxes, enhancement prompt textbox, max-edge slider (600–3000px), grayscale checkbox, deskew checkbox, Connect/Load buttons, image selector dropdown.

**Gradio event wiring** is at the bottom of the file (lines ~296–326). All button clicks map inputs → function → outputs.

### `config.py` — Environment Config

Loads `.env` via `python-dotenv` at import time. Exposes:
- `GEMINI_API_KEY` — required, no default
- `GEMINI_MODEL` — default `"gemini-2.0-flash-exp"`
- `INPUT_FOLDER_ID`, `OUTPUT_FOLDER_ID` — default empty
- `DEFAULT_PROMPT` — long academic enhancement prompt string
- `OUTPUT_MAX_EDGE` — default `1200` (pixels)
- `OUTPUT_GRAYSCALE` — default `True`

### `services/drive_service.py` — DriveService class

**Auth:** OAuth2 desktop flow using `credentials.json` → saves `token.json`. Auto-refreshes expired tokens. Scope: full Drive access.

**Methods:**
- `authenticate()` — loads/refreshes/creates OAuth credentials, builds Drive v3 service
- `is_authenticated()` — checks if service object exists
- `list_folders()` — queries folders (non-trashed), returns `[{id, name}]`, max 100
- `list_images(folder_id)` — queries image files in a folder, returns `[{id, name, mimeType}]`, max 500
- `download_file(file_id, dest_path)` — streams file to local path via `MediaIoBaseDownload`
- `upload_file(file_path, folder_id, name=None)` — uploads to Drive folder, resumable, returns `{id, webViewLink}`

### `services/gemini_service.py` — GeminiService class + helpers

**GeminiService:**
- `enhance_image(image_path, prompt)` — uploads file to Gemini, calls `generate_content` with `IMAGE+TEXT` modalities, returns `(image_bytes, mime_type)` or `(None, None)`
- `batch_enhance(image_paths, prompt, progress_callback=None)` — **sequential loop**, calls `enhance_image` per image, collects results as `[{input, data, ext, success}]`, reports progress via callback

**Standalone helpers:**
- `_mime_to_ext(mime_type)` — maps `"image/png"` → `.png`, `"image/jpeg"` → `.jpg`, `"image/webp"` → `.webp`, default `.png`
- `postprocess_image(image_data, max_edge, grayscale)` — resizes so longest edge = `max_edge` (LANCZOS), optional grayscale conversion, outputs PNG (grayscale) or JPEG (color)

## Key Behaviors

- **Batch is sequential**: each image gets its own Gemini API call (one upload + one generate_content per image). No parallelism or multi-image sessions.
- **Temp files**: all processing uses temp dirs (`/tmp/gemini_enhancer/` for results, separate temp dirs for downloads). Input temp dirs are cleaned up after processing.
- **Deskew**: appends a text instruction to the prompt rather than doing image-level rotation. Only appended if not already present in the prompt.
- **Postprocessing**: always resizes to `max_edge` and optionally converts to grayscale before saving/uploading.

## Tech Stack

- **UI**: Gradio (`app.py`, port 7860)
- **AI**: `google-genai` SDK with Gemini 2.0 Flash (image output mode)
- **Storage**: Google Drive API v3 (OAuth2 desktop flow)
- **Config**: `python-dotenv` via `.env`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in GEMINI_API_KEY
```

Place Google OAuth credentials as `credentials.json` in project root (from Google Cloud Console → Desktop OAuth client).

## Run

```bash
python app.py
```

Opens Gradio at http://localhost:7860.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (none) | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-2.0-flash-exp` | Gemini model name |
| `INPUT_FOLDER_ID` | (empty) | Default input Drive folder ID |
| `OUTPUT_FOLDER_ID` | (empty) | Default output Drive folder ID |
| `DEFAULT_PROMPT` | academic prompt | Default enhancement instructions |
| `OUTPUT_MAX_EDGE` | `1200` | Max pixel dimension for output |
| `OUTPUT_GRAYSCALE` | `true` | Convert output to grayscale |

## Key Files (not committed)

- `credentials.json` — Google OAuth client secrets (from Cloud Console)
- `token.json` — Auto-generated OAuth token after first auth
