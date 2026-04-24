# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A local app with a Gradio UI that enhances images using Google Gemini. Reads source images from Google Drive, sends them to Gemini for processing, and uploads results back to Google Drive.

## Architecture

```
app.py                  # Gradio UI + orchestration
config.py               # Loads .env variables
services/
  drive_service.py      # Google Drive auth, list/download/upload
  gemini_service.py     # Gemini API — single + batch image enhancement
```

Data flow: Google Drive (input) → download → Gemini API → download results → Google Drive (output)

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

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio API key |
| `GEMINI_MODEL` | Model name (default: `gemini-2.0-flash-exp`) |
| `INPUT_FOLDER_ID` | Default input Drive folder ID |
| `OUTPUT_FOLDER_ID` | Default output Drive folder ID |

## Key Files

- `credentials.json` — Google OAuth client secrets (not committed, from Cloud Console)
- `token.json` — Auto-generated OAuth token after first auth (not committed)
