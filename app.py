import atexit
import os
import shutil
import signal
import tempfile
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import gradio as gr
from google.genai.errors import ServerError
from statics.theme import build_theme

from config import (
    DEFAULT_PROMPT,
    GEMINI_MODEL,
    OUTPUT_GRAYSCALE,
    PROMPT_LIBRARY,
)
from services.gemini_service import (
    GeminiService,
    postprocess_image,
    _mime_to_ext,
)
from services.database import init_db

init_db()

DESkew_SUFFIX = " Correct any skew or tilt to make the image perfectly aligned and straight."

STATIC_DIR = os.path.join(os.path.dirname(__file__), "statics")
PERSIST_DIR = os.path.join(tempfile.gettempdir(), "gemini_enhancer")


def cleanup_on_exit():
    if os.path.isdir(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR, ignore_errors=True)


atexit.register(cleanup_on_exit)
signal.signal(signal.SIGTERM, lambda *_: (cleanup_on_exit(), os._exit(0)))

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}

MODEL_OPTIONS = [
    "gemini-3.1-flash-image-preview",
    "gemini-2.0-flash-exp",
    "gemini-2.5-flash-preview-05-20",
]


def load_css():
    css_path = os.path.join(STATIC_DIR, "style.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            return f.read()
    return ""


def get_gemini(api_key, model=None):
    if not api_key or not api_key.strip():
        return None
    return GeminiService(api_key=api_key, model=model or GEMINI_MODEL)


def build_prompt(base_prompt, deskew):
    prompt = base_prompt
    if deskew and "correct any skew" not in prompt.lower():
        prompt += DESKEW_SUFFIX
    return prompt


def validate_files(file_paths):
    errors = []
    valid = []
    for f in file_paths:
        ext = os.path.splitext(f)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"{os.path.basename(f)}: unsupported format ({ext})")
            continue
        size = os.path.getsize(f)
        if size > MAX_FILE_SIZE:
            errors.append(f"{os.path.basename(f)}: too large ({size // 1024 // 1024}MB, max 20MB)")
            continue
        valid.append(f)
    return valid, errors


def on_preset_select(preset_name):
    prompt = PROMPT_LIBRARY.get(preset_name, DEFAULT_PROMPT)
    return prompt


def clear_cache():
    cleared = 0
    freed = 0
    if os.path.isdir(PERSIST_DIR):
        for f in os.listdir(PERSIST_DIR):
            fp = os.path.join(PERSIST_DIR, f)
            if os.path.isfile(fp):
                freed += os.path.getsize(fp)
                os.remove(fp)
                cleared += 1
    mb = freed / (1024 * 1024)
    return f"Cleared {cleared} files, freed {mb:.1f} MB"


# --- Processing functions ---

def process_single(api_key, image, prompt, grayscale, deskew, model=None):
    gemini = get_gemini(api_key, model)
    if not gemini:
        return None, None, "Enter your Gemini API key in the sidebar."
    if not image:
        return None, None, "Upload an image first."

    valid, errors = validate_files([image])
    if errors:
        return None, image, errors[0]

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return None, None, "Enter an enhancement prompt."

    try:
        image_data, mime_type = gemini.enhance_image(image, full_prompt)
    except ServerError as e:
        if e.code == 429:
            return None, image, "Rate limited by API. Wait a moment and try again."
        return None, image, f"Gemini server error ({e.code}): {e}"
    except Exception as e:
        return None, image, f"Gemini error: {e}"

    if not image_data:
        return None, image, "Gemini returned no image. Try a different prompt."

    image_data, mime_type = postprocess_image(image_data, grayscale)

    ext = _mime_to_ext(mime_type)
    basename = os.path.splitext(os.path.basename(image))[0]
    out_name = f"enhanced_{basename}{ext}"
    os.makedirs(PERSIST_DIR, exist_ok=True)
    out_path = os.path.join(PERSIST_DIR, out_name)
    with open(out_path, "wb") as f:
        f.write(image_data)

    return out_path, image, f"Done. Enhanced: {os.path.basename(image)}"


def submit_batch_job(api_key, images, prompt, grayscale, deskew, model=None, progress=gr.Progress()):
    gemini = get_gemini(api_key, model)
    if not gemini:
        return "Enter your Gemini API key in the sidebar.", "", ""
    if not images:
        return "Upload images first.", "", ""

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return "Enter an enhancement prompt.", "", ""

    valid, errors = validate_files(images)
    if errors:
        return f"Invalid files: {'; '.join(errors)}", "", ""
    if not valid:
        return "No valid images to process.", "", ""

    phase_labels = {
        "uploading": "Uploading images to Gemini",
        "submitting": "Submitting batch job",
    }

    def on_progress(current, total, phase="submitting"):
        label = phase_labels.get(phase, phase)
        progress(current / (total or 1), desc=f"{label} ({current}/{total})...")

    try:
        batch_id = gemini.submit_batch(valid, full_prompt, on_progress)
    except Exception as e:
        tb = traceback.format_exc()
        return f"Error submitting batch: {e}\n\n{tb}", "", ""

    total = len(valid)
    status = f"Batch submitted successfully! {total} images queued."
    return status, batch_id, batch_id


def check_batch_status(api_key, batch_id, model=None):
    if not api_key or not api_key.strip():
        return "Enter your Gemini API key in the sidebar."
    if not batch_id or not batch_id.strip():
        return "Enter a batch ID to check."

    gemini = get_gemini(api_key, model)
    if not gemini:
        return "Enter your Gemini API key in the sidebar."

    result = gemini.check_batch(batch_id.strip())
    status = result["status"]
    detail = result["state_detail"]

    if status == "PROCESSING":
        return f"Batch is still processing. State: {detail}. Check again later."
    elif status == "SUCCEEDED":
        return "Batch completed! Click 'Retrieve Results' to download images."
    elif status == "FAILED":
        return f"Batch failed: {result['error_message']}"
    elif status == "NOT_FOUND":
        return "Batch not found. Verify the ID is correct."
    else:
        return f"Error checking batch: {result['error_message']}"


def retrieve_batch_results(api_key, batch_id, grayscale, model=None, progress=gr.Progress()):
    if not api_key or not api_key.strip():
        return [], "Enter your Gemini API key in the sidebar."
    if not batch_id or not batch_id.strip():
        return [], "Enter a batch ID to retrieve."

    gemini = get_gemini(api_key, model)
    if not gemini:
        return [], "Enter your Gemini API key in the sidebar."

    def on_progress(current, total, phase="downloading"):
        progress(current / (total or 1), desc=f"Downloading results ({current}/{total})...")

    try:
        results, summary = gemini.retrieve_batch(
            batch_id.strip(), grayscale, on_progress,
        )
    except FileNotFoundError as e:
        return [], str(e)
    except Exception as e:
        return [], f"Error retrieving batch: {e}"

    os.makedirs(PERSIST_DIR, exist_ok=True)

    gallery_paths = []
    for r in results:
        if not r["success"]:
            continue
        basename = os.path.splitext(os.path.basename(r["input"]))[0]
        out_name = f"enhanced_{basename}{r['ext']}"
        out_path = os.path.join(PERSIST_DIR, out_name)
        with open(out_path, "wb") as f:
            f.write(r["data"])
        gallery_paths.append(out_path)

    ok = len(gallery_paths)
    total = len(results)
    status = f"{summary} {ok}/{total} saved."
    return gallery_paths, status


MAX_RETRIES = 3
RETRY_BASE_DELAY = 10


def process_sequential(api_key, images, prompt, grayscale, deskew, workers, model=None, progress=gr.Progress()):
    gemini = get_gemini(api_key, model)
    if not gemini:
        return [], [], "Enter your Gemini API key in the sidebar."
    if not images:
        return [], [], "Upload images first."

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return [], [], "Enter an enhancement prompt."

    valid, errors = validate_files(images)
    if not valid:
        return [], [], f"No valid images. {'; '.join(errors)}"

    total = len(valid)
    max_workers = max(1, min(int(workers), 5))

    progress(0, desc=f"Processing {total} images ({max_workers} workers)...")

    results_lock = threading.Lock()
    completed_count = [0]

    def enhance_one(img_path):
        basename = os.path.splitext(os.path.basename(img_path))[0]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                image_data, mime_type = gemini.enhance_image(img_path, full_prompt)
                if not image_data:
                    with results_lock:
                        completed_count[0] += 1
                        progress(completed_count[0] / total, desc=f"[{completed_count[0]}/{total}] {basename} — no image returned")
                    return {"input": img_path, "error": "No image returned", "success": False}
                break
            except ServerError as e:
                if e.code == 429:
                    delay = RETRY_BASE_DELAY * attempt * 2
                    time.sleep(delay)
                    continue
                if e.code in (503, 504) and attempt < MAX_RETRIES:
                    delay = RETRY_BASE_DELAY * attempt
                    time.sleep(delay)
                    continue
                with results_lock:
                    completed_count[0] += 1
                return {"input": img_path, "error": f"Server error {e.code}", "success": False}
            except Exception as e:
                with results_lock:
                    completed_count[0] += 1
                return {"input": img_path, "error": str(e), "success": False}

        image_data, mime_type = postprocess_image(image_data, grayscale)
        ext = _mime_to_ext(mime_type)
        out_name = f"enhanced_{basename}{ext}"
        os.makedirs(PERSIST_DIR, exist_ok=True)
        out_path = os.path.join(PERSIST_DIR, out_name)
        with open(out_path, "wb") as f:
            f.write(image_data)

        with results_lock:
            completed_count[0] += 1
            progress(completed_count[0] / total, desc=f"[{completed_count[0]}/{total}] {basename}")

        return {"input": img_path, "data": image_data, "ext": ext, "success": True, "output": out_path}

    gallery_paths = []
    original_paths = []
    failed = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(enhance_one, img): img for img in valid}
        for future in as_completed(futures):
            r = future.result()
            if r["success"]:
                gallery_paths.append(r["output"])
                original_paths.append(r["input"])
            else:
                name = os.path.basename(r["input"])
                failed.append(f"{name} ({r['error']})")

    progress(1.0, desc="Done")
    summary = f"Done. {len(gallery_paths)}/{total} enhanced."
    if failed:
        summary += f" Failed: {'; '.join(failed)}"
    if errors:
        summary += f" Skipped: {'; '.join(errors)}"
    return gallery_paths, original_paths, summary


def export_all_batch():
    if not os.path.isdir(PERSIST_DIR):
        return None
    enhanced = [
        f for f in os.listdir(PERSIST_DIR)
        if f.startswith("enhanced_") and os.path.isfile(os.path.join(PERSIST_DIR, f))
    ]
    if not enhanced:
        return None
    zip_path = os.path.join(PERSIST_DIR, "export_all.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in enhanced:
            zf.write(os.path.join(PERSIST_DIR, fname), fname)
    return zip_path


# --- UI ---

prompt_choices = list(PROMPT_LIBRARY.keys())

with gr.Blocks(title="Gemini Image Enhancer") as app:
    gr.HTML("""
        <div class="app-header">
            <h1>Gemini Image Enhancer</h1>
            <p>Enhance images with AI. Upload, process, download.</p>
        </div>
    """)

    with gr.Row():
        with gr.Sidebar(open=False, width=280):
            gr.Markdown("### API Key")
            api_key = gr.Textbox(
                label="Gemini API Key",
                type="password",
                placeholder="Paste your key here",
                info="Get one at aistudio.google.com",
            )

            with gr.Accordion("Settings", open=False):
                model_select = gr.Dropdown(
                    label="Model",
                    choices=MODEL_OPTIONS,
                    value=GEMINI_MODEL,
                    allow_custom_value=True,
                )

            cache_btn = gr.Button("Clear Cache", variant="secondary")
            cache_status = gr.Textbox(show_label=False, interactive=False, elem_classes=["status-text"])

        with gr.Column(scale=1):
            with gr.Tabs():
                # --- Sequential (primary) ---
                with gr.Tab("Sequential"):
                    seq_input = gr.File(label="Upload", file_count="multiple", file_types=["image"])
                    with gr.Row():
                        seq_preset = gr.Dropdown(label="Prompt Preset", choices=prompt_choices, value="Academic Publication", scale=1)
                        seq_workers = gr.Slider(minimum=1, maximum=5, value=3, step=1, label="Workers", scale=1)
                    seq_prompt = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT, lines=3)
                    with gr.Row():
                        seq_grayscale = gr.Checkbox(label="Grayscale", value=OUTPUT_GRAYSCALE)
                        seq_deskew = gr.Checkbox(label="Auto Deskew", value=True)
                    with gr.Row():
                        seq_btn = gr.Button("Process Sequentially", variant="primary")
                        export_seq_btn = gr.DownloadButton("Export ZIP", variant="secondary")
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**Original**")
                            seq_original_gallery = gr.Gallery(columns=4, height=200)
                        with gr.Column():
                            gr.Markdown("**Enhanced**")
                            seq_gallery = gr.Gallery(label="Results", columns=4, height=200)
                    seq_status = gr.Textbox(show_label=False, interactive=False, elem_classes=["status-text"])

                # --- Single ---
                with gr.Tab("Single"):
                    single_input = gr.Image(label="Upload", type="filepath")
                    single_preset = gr.Dropdown(label="Prompt Preset", choices=prompt_choices, value="Academic Publication")
                    prompt = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT, lines=3)
                    with gr.Row():
                        grayscale = gr.Checkbox(label="Grayscale", value=OUTPUT_GRAYSCALE)
                        deskew = gr.Checkbox(label="Auto Deskew", value=True)
                    with gr.Row():
                        single_btn = gr.Button("Enhance", variant="primary")
                        export_single_btn = gr.DownloadButton("Download", variant="secondary")
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**Original**")
                            single_original = gr.Image(label="Original", type="filepath", interactive=False)
                        with gr.Column():
                            gr.Markdown("**Enhanced**")
                            single_result = gr.Image(label="Result", type="filepath")
                    single_status = gr.Textbox(show_label=False, interactive=False, elem_classes=["status-text"])

                # --- Batch ---
                with gr.Tab("Batch"):
                    gr.Markdown("### Submit Batch Job")
                    batch_input = gr.File(label="Upload", file_count="multiple", file_types=["image"])
                    batch_preset = gr.Dropdown(label="Prompt Preset", choices=prompt_choices, value="Academic Publication")
                    batch_prompt = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT, lines=3)
                    with gr.Row():
                        batch_grayscale = gr.Checkbox(label="Grayscale", value=OUTPUT_GRAYSCALE)
                        batch_deskew = gr.Checkbox(label="Auto Deskew", value=True)
                    submit_btn = gr.Button("Submit Batch", variant="primary")
                    batch_submit_status = gr.Textbox(label="Submission Status", interactive=False, elem_classes=["status-text"])
                    batch_id_display = gr.Textbox(
                        label="Batch ID",
                        interactive=False,
                        placeholder="Batch ID will appear here after submission",
                    )

                    gr.Markdown("---")

                    gr.Markdown("### Retrieve Results")
                    retrieve_batch_id = gr.Textbox(
                        label="Batch ID",
                        placeholder="Paste batch ID here, or use the ID from above",
                        lines=1,
                    )
                    with gr.Row():
                        check_btn = gr.Button("Check Status", variant="secondary")
                        retrieve_btn = gr.Button("Retrieve Results", variant="primary")
                    batch_retrieve_status = gr.Textbox(label="Status", interactive=False, elem_classes=["status-text"])
                    with gr.Row():
                        export_batch_btn = gr.DownloadButton("Export ZIP", variant="secondary")
                    result_gallery = gr.Gallery(label="Results", columns=4, height=260)

    # --- Events ---
    # Prompt presets
    seq_preset.select(on_preset_select, inputs=[seq_preset], outputs=[seq_prompt])
    single_preset.select(on_preset_select, inputs=[single_preset], outputs=[prompt])
    batch_preset.select(on_preset_select, inputs=[batch_preset], outputs=[batch_prompt])

    # Single
    single_btn.click(
        process_single,
        inputs=[api_key, single_input, prompt, grayscale, deskew, model_select],
        outputs=[single_result, single_original, single_status],
    )
    export_single_btn.click(
        lambda path: path if path and os.path.exists(path) else None,
        inputs=[single_result],
        outputs=export_single_btn,
    )

    # Batch
    submit_btn.click(
        submit_batch_job,
        inputs=[api_key, batch_input, batch_prompt, batch_grayscale, batch_deskew, model_select],
        outputs=[batch_submit_status, batch_id_display, retrieve_batch_id],
    )
    check_btn.click(
        check_batch_status,
        inputs=[api_key, retrieve_batch_id, model_select],
        outputs=[batch_retrieve_status],
    )
    retrieve_btn.click(
        retrieve_batch_results,
        inputs=[api_key, retrieve_batch_id, batch_grayscale, model_select],
        outputs=[result_gallery, batch_retrieve_status],
    )
    export_batch_btn.click(export_all_batch, outputs=export_batch_btn)

    # Sequential
    seq_btn.click(
        process_sequential,
        inputs=[api_key, seq_input, seq_prompt, seq_grayscale, seq_deskew, seq_workers, model_select],
        outputs=[seq_gallery, seq_original_gallery, seq_status],
    )
    export_seq_btn.click(export_all_batch, outputs=export_seq_btn)

    # Cache
    cache_btn.click(clear_cache, outputs=[cache_status])

if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=build_theme(),
        css=load_css(),
    )
