import os
import shutil
import tempfile
import time
import zipfile

import gradio as gr
from google.genai.errors import ServerError
from statics.theme import build_theme

from config import (
    DEFAULT_PROMPT,
    GEMINI_MODEL,
    OUTPUT_MAX_EDGE,
    OUTPUT_GRAYSCALE,
)
from services.gemini_service import GeminiService, postprocess_image, _mime_to_ext

DESkew_SUFFIX = " Correct any skew or tilt to make the image perfectly aligned and straight."

PERSIST_DIR = os.path.join(tempfile.gettempdir(), "gemini_enhancer")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "statics")


def load_css():
    css_path = os.path.join(STATIC_DIR, "style.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            return f.read()
    return ""


def get_gemini(api_key):
    if not api_key or not api_key.strip():
        return None
    return GeminiService(api_key=api_key, model=GEMINI_MODEL)


def build_prompt(base_prompt, deskew):
    prompt = base_prompt
    if deskew and "correct any skew" not in prompt.lower():
        prompt += DESKEW_SUFFIX
    return prompt


# --- Processing functions ---

def process_single(api_key, image, prompt, max_edge, grayscale, deskew):
    gemini = get_gemini(api_key)
    if not gemini:
        return None, "Enter your Gemini API key in the sidebar."
    if not image:
        return None, "Upload an image first."

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return None, "Enter an enhancement prompt."

    try:
        image_data, mime_type = gemini.enhance_image(image, full_prompt)
    except Exception as e:
        return None, f"Gemini error: {e}"

    if not image_data:
        return None, "Gemini returned no image. Try a different prompt."

    image_data, mime_type = postprocess_image(image_data, int(max_edge), grayscale)

    ext = _mime_to_ext(mime_type)
    basename = os.path.splitext(os.path.basename(image))[0]
    out_name = f"enhanced_{basename}{ext}"
    os.makedirs(PERSIST_DIR, exist_ok=True)
    out_path = os.path.join(PERSIST_DIR, out_name)
    with open(out_path, "wb") as f:
        f.write(image_data)

    return out_path, f"Done. Enhanced: {os.path.basename(image)}"


def submit_batch_job(api_key, images, prompt, max_edge, grayscale, deskew, progress=gr.Progress()):
    gemini = get_gemini(api_key)
    if not gemini:
        return "Enter your Gemini API key in the sidebar.", "", ""
    if not images:
        return "Upload images first.", "", ""

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return "Enter an enhancement prompt.", "", ""

    input_paths = [img for img in images]

    phase_labels = {
        "uploading": "Uploading images to Gemini",
        "submitting": "Submitting batch job",
    }

    def on_progress(current, total, phase="submitting"):
        label = phase_labels.get(phase, phase)
        progress(current / (total or 1), desc=f"{label} ({current}/{total})...")

    try:
        batch_id = gemini.submit_batch(input_paths, full_prompt, on_progress)
    except Exception as e:
        return f"Error submitting batch: {e}", "", ""

    total = len(input_paths)
    status = f"Batch submitted successfully! {total} images queued."
    return status, batch_id, batch_id


def check_batch_status(api_key, batch_id):
    if not api_key or not api_key.strip():
        return "Enter your Gemini API key in the sidebar."
    if not batch_id or not batch_id.strip():
        return "Enter a batch ID to check."

    gemini = get_gemini(api_key)
    if not gemini:
        return "Enter your Gemini API key in the sidebar."

    result = gemini.check_batch(batch_id.strip())
    status = result["status"]
    detail = result["state_detail"]

    if status == "PROCESSING":
        return f"Batch is still processing. State: {detail}. Check again later."
    elif status == "SUCCEEDED":
        return f"Batch completed! Click 'Retrieve Results' to download images."
    elif status == "FAILED":
        return f"Batch failed: {result['error_message']}"
    elif status == "NOT_FOUND":
        return f"Batch not found. Verify the ID is correct."
    else:
        return f"Error checking batch: {result['error_message']}"


def retrieve_batch_results(api_key, batch_id, max_edge, grayscale, progress=gr.Progress()):
    if not api_key or not api_key.strip():
        return [], "Enter your Gemini API key in the sidebar."
    if not batch_id or not batch_id.strip():
        return [], "Enter a batch ID to retrieve."

    gemini = get_gemini(api_key)
    if not gemini:
        return [], "Enter your Gemini API key in the sidebar."

    def on_progress(current, total, phase="downloading"):
        progress(current / (total or 1), desc=f"Downloading results ({current}/{total})...")

    try:
        results, summary = gemini.retrieve_batch(
            batch_id.strip(), int(max_edge), grayscale, on_progress,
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


def _enhance_with_retries(gemini, img_path, prompt, max_edge, grayscale, progress, idx, total):
    basename = os.path.splitext(os.path.basename(img_path))[0]

    for attempt in range(1, MAX_RETRIES + 1):
        desc = f"[{idx}/{total}] {basename}"
        if attempt > 1:
            desc += f" (retry {attempt}/{MAX_RETRIES})"
        progress((idx - 1) / total, desc=desc)

        try:
            image_data, mime_type = gemini.enhance_image(img_path, prompt)
            if not image_data:
                return None, "No image returned"
            break
        except ServerError as e:
            if e.code in (503, 504) and attempt < MAX_RETRIES:
                delay = RETRY_BASE_DELAY * attempt
                progress((idx - 1) / total, desc=f"[{idx}/{total}] {basename} — {e.code}, retrying in {delay}s...")
                time.sleep(delay)
                continue
            return None, f"Server error {e.code}"
        except Exception as e:
            return None, str(e)

    image_data, mime_type = postprocess_image(image_data, int(max_edge), grayscale)
    ext = _mime_to_ext(mime_type)
    out_name = f"enhanced_{basename}{ext}"
    os.makedirs(PERSIST_DIR, exist_ok=True)
    out_path = os.path.join(PERSIST_DIR, out_name)
    with open(out_path, "wb") as f:
        f.write(image_data)
    return out_path, None


def process_sequential(api_key, images, prompt, max_edge, grayscale, deskew, progress=gr.Progress()):
    gemini = get_gemini(api_key)
    if not gemini:
        return [], "Enter your Gemini API key in the sidebar."
    if not images:
        return [], "Upload images first."

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return [], "Enter an enhancement prompt."

    total = len(images)
    gallery_paths = []
    failed = []

    for i, img_path in enumerate(images, start=1):
        out_path, err = _enhance_with_retries(
            gemini, img_path, full_prompt, max_edge, grayscale, progress, i, total,
        )
        if out_path:
            gallery_paths.append(out_path)
        else:
            name = os.path.basename(img_path)
            failed.append(f"{name} ({err})")

    progress(1.0, desc="Done")
    summary = f"Done. {len(gallery_paths)}/{total} enhanced."
    if failed:
        summary += f" Failed: {'; '.join(failed)}"
    return gallery_paths, summary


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

        with gr.Column(scale=1):
            with gr.Tabs():
                # --- Sequential (primary) ---
                with gr.Tab("Sequential"):
                    seq_input = gr.File(label="Upload", file_count="multiple", file_types=["image"])
                    seq_prompt = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT, lines=3)
                    with gr.Row():
                        seq_max_edge = gr.Slider(minimum=300, maximum=1500, value=OUTPUT_MAX_EDGE, step=100, label="Max Edge (px)")
                        seq_grayscale = gr.Checkbox(label="Grayscale", value=OUTPUT_GRAYSCALE)
                        seq_deskew = gr.Checkbox(label="Auto Deskew", value=True)
                    with gr.Row():
                        seq_btn = gr.Button("Process Sequentially", variant="primary")
                        export_seq_btn = gr.DownloadButton("Export ZIP", variant="secondary")
                    seq_gallery = gr.Gallery(label="Results", columns=4, height=260)
                    seq_status = gr.Textbox(show_label=False, interactive=False, elem_classes=["status-text"])

                # --- Single ---
                with gr.Tab("Single"):
                    single_input = gr.Image(label="Upload", type="filepath")
                    prompt = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT, lines=3)
                    with gr.Row():
                        max_edge = gr.Slider(minimum=300, maximum=1500, value=OUTPUT_MAX_EDGE, step=100, label="Max Edge (px)")
                        grayscale = gr.Checkbox(label="Grayscale", value=OUTPUT_GRAYSCALE)
                        deskew = gr.Checkbox(label="Auto Deskew", value=True)
                    with gr.Row():
                        single_btn = gr.Button("Enhance", variant="primary")
                        export_single_btn = gr.DownloadButton("Download", variant="secondary")
                    single_result = gr.Image(label="Result", type="filepath")
                    single_status = gr.Textbox(show_label=False, interactive=False, elem_classes=["status-text"])

                # --- Batch ---
                with gr.Tab("Batch"):
                    gr.Markdown("### Submit Batch Job")
                    batch_input = gr.File(label="Upload", file_count="multiple", file_types=["image"])
                    batch_prompt = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT, lines=3)
                    with gr.Row():
                        batch_max_edge = gr.Slider(minimum=300, maximum=1500, value=OUTPUT_MAX_EDGE, step=100, label="Max Edge (px)")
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
    single_btn.click(
        process_single,
        inputs=[api_key, single_input, prompt, max_edge, grayscale, deskew],
        outputs=[single_result, single_status],
    )
    export_single_btn.click(
        lambda path: path if path and os.path.exists(path) else None,
        inputs=[single_result],
        outputs=export_single_btn,
    )
    submit_btn.click(
        submit_batch_job,
        inputs=[api_key, batch_input, batch_prompt, batch_max_edge, batch_grayscale, batch_deskew],
        outputs=[batch_submit_status, batch_id_display, retrieve_batch_id],
    )
    check_btn.click(
        check_batch_status,
        inputs=[api_key, retrieve_batch_id],
        outputs=[batch_retrieve_status],
    )
    retrieve_btn.click(
        retrieve_batch_results,
        inputs=[api_key, retrieve_batch_id, batch_max_edge, batch_grayscale],
        outputs=[result_gallery, batch_retrieve_status],
    )
    export_batch_btn.click(export_all_batch, outputs=export_batch_btn)
    seq_btn.click(
        process_sequential,
        inputs=[api_key, seq_input, seq_prompt, seq_max_edge, seq_grayscale, seq_deskew],
        outputs=[seq_gallery, seq_status],
    )
    export_seq_btn.click(export_all_batch, outputs=export_seq_btn)

if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=build_theme(),
        css=load_css(),
    )
