import os
import shutil
import tempfile
import zipfile

import gradio as gr

from config import (
    DEFAULT_PROMPT,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    INPUT_FOLDER_ID,
    OUTPUT_FOLDER_ID,
    OUTPUT_MAX_EDGE,
    OUTPUT_GRAYSCALE,
)
from services.drive_service import DriveService
from services.gemini_service import GeminiService, postprocess_image

drive = DriveService()
gemini = GeminiService(api_key=GEMINI_API_KEY, model=GEMINI_MODEL)

DESkew_SUFFIX = " Correct any skew or tilt to make the image perfectly aligned and straight."


def build_prompt(base_prompt, deskew):
    prompt = base_prompt
    if deskew and "correct any skew" not in prompt.lower():
        prompt += DESKEW_SUFFIX
    return prompt


def authenticate_drive():
    try:
        drive.authenticate()
        return "Connected to Google Drive"
    except Exception as e:
        return f"Error: {e}"


def load_folders():
    if not drive.is_authenticated():
        return gr.update(choices=[]), "Authenticate first."
    folders = drive.list_folders()
    choices = [(f["name"], f["id"]) for f in folders]
    return gr.update(choices=choices), f"Found {len(choices)} folders."


def list_images_in_folder(folder_id):
    if not drive.is_authenticated():
        return gr.update(choices=[]), "Authenticate first."
    if not folder_id:
        return gr.update(choices=[]), "Select a folder first."
    images = drive.list_images(folder_id)
    choices = [(img["name"], img["id"]) for img in images]
    return gr.update(choices=choices), f"Found {len(choices)} images."


def process_single(input_folder, output_folder_id, selected_image, prompt, max_edge, grayscale, deskew):
    if not drive.is_authenticated():
        return None, "Authenticate with Google Drive first."

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return None, "Enter an enhancement prompt."

    images = drive.list_images(input_folder)
    if not images:
        return None, "No images found in the input folder."

    target = images[0]
    if selected_image:
        for img in images:
            if img["id"] == selected_image:
                target = img
                break

    tmpdir = tempfile.mkdtemp()

    input_path = os.path.join(tmpdir, target["name"])
    drive.download_file(target["id"], input_path)

    try:
        image_data, mime_type = gemini.enhance_image(input_path, full_prompt)
    except Exception as e:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return None, f"Gemini error: {e}"

    if not image_data:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return None, "Gemini returned no image. Try a different prompt."

    image_data, mime_type = postprocess_image(image_data, int(max_edge), grayscale)

    from services.gemini_service import _mime_to_ext

    ext = _mime_to_ext(mime_type)
    basename = os.path.splitext(target["name"])[0]
    out_name = f"enhanced_{basename}{ext}"
    # Use OS temp dir so file survives for Gradio display + download
    persist_dir = os.path.join(tempfile.gettempdir(), "gemini_enhancer")
    os.makedirs(persist_dir, exist_ok=True)
    out_path = os.path.join(persist_dir, out_name)
    with open(out_path, "wb") as f:
        f.write(image_data)

    drive_link = ""
    if output_folder_id:
        drive.upload_file(out_path, output_folder_id, name=out_name)
        drive_link = " Uploaded to Drive."

    shutil.rmtree(tmpdir, ignore_errors=True)
    return out_path, f"Done. Enhanced: {target['name']}.{drive_link} Use the download button to save locally."


def process_batch(input_folder, output_folder_id, prompt, max_edge, grayscale, deskew, progress=gr.Progress()):
    if not drive.is_authenticated():
        return [], "Authenticate with Google Drive first."

    full_prompt = build_prompt(prompt, deskew)
    if not full_prompt.strip():
        return [], "Enter an enhancement prompt."

    progress(0, desc="Scanning Google Drive for images...")
    images = drive.list_images(input_folder)
    if not images:
        return [], "No images found in the input folder."

    input_dir = tempfile.mkdtemp()

    for i, img in enumerate(images):
        progress(i / len(images), desc=f"Downloading {img['name']}...")
        dest = os.path.join(input_dir, img["name"])
        drive.download_file(img["id"], dest)

    input_paths = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
    ]

    def on_progress(current, total):
        progress(current / total, desc=f"Processing {current}/{total}...")

    results = gemini.batch_enhance(input_paths, full_prompt, on_progress)

    persist_dir = os.path.join(tempfile.gettempdir(), "gemini_enhancer")
    os.makedirs(persist_dir, exist_ok=True)

    gallery_paths = []
    uploaded_count = 0
    for r in results:
        if not r["success"]:
            continue
        r["data"], _ = postprocess_image(r["data"], int(max_edge), grayscale)
        basename = os.path.splitext(os.path.basename(r["input"]))[0]
        out_name = f"enhanced_{basename}{r['ext']}"
        out_path = os.path.join(persist_dir, out_name)
        with open(out_path, "wb") as f:
            f.write(r["data"])

        if output_folder_id:
            drive.upload_file(out_path, output_folder_id, name=out_name)
            uploaded_count += 1
        gallery_paths.append(out_path)

    shutil.rmtree(input_dir, ignore_errors=True)

    drive_msg = f" Uploaded {uploaded_count} to Drive." if output_folder_id else ""
    summary = f"Done. {len(gallery_paths)}/{len(images)} enhanced.{drive_msg} Use 'Export All as ZIP' to download."
    return gallery_paths, summary


def refresh_preview(input_folder, progress=gr.Progress()):
    if not drive.is_authenticated():
        return [], "Authenticate first."
    images = drive.list_images(input_folder)
    if not images:
        return [], "No images found."

    preview_dir = os.path.join(tempfile.gettempdir(), "gemini_enhancer_preview")
    os.makedirs(preview_dir, exist_ok=True)

    paths = []
    for i, img in enumerate(images[:20]):
        progress(i / min(len(images), 20), desc=f"Loading preview {i+1}...")
        dest = os.path.join(preview_dir, img["name"])
        drive.download_file(img["id"], dest)
        paths.append(dest)
    return paths, f"Showing {len(paths)} of {len(images)} images."


def export_single(image_path):
    if not image_path or not os.path.exists(image_path):
        return None
    return image_path


def export_all_batch():
    persist_dir = os.path.join(tempfile.gettempdir(), "gemini_enhancer")
    if not os.path.isdir(persist_dir):
        return None
    enhanced = [
        f for f in os.listdir(persist_dir)
        if f.startswith("enhanced_") and os.path.isfile(os.path.join(persist_dir, f))
    ]
    if not enhanced:
        return None
    zip_path = os.path.join(persist_dir, "export_all.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in enhanced:
            zf.write(os.path.join(persist_dir, fname), fname)
    return zip_path


with gr.Blocks(title="Gemini Image Enhancer", theme=gr.themes.Soft()) as app:
    gr.Markdown("# Gemini Image Enhancer")
    gr.Markdown(
        "Enhance images from Google Drive using Gemini AI. "
        "Results are uploaded to Drive. Use the download buttons to save locally."
    )

    with gr.Row():
        drive_status = gr.Textbox(
            label="Drive Status", value="Not connected", interactive=False
        )
        auth_btn = gr.Button("Connect Google Drive")
        load_btn = gr.Button("Load Folders")

    folder_msg = gr.Textbox(label="", visible=False)

    with gr.Row():
        input_folder = gr.Textbox(
            label="Input Folder ID",
            value=INPUT_FOLDER_ID,
            placeholder="Paste Google Drive folder ID",
        )
        output_folder = gr.Textbox(
            label="Output Folder ID",
            value=OUTPUT_FOLDER_ID,
            placeholder="Paste Google Drive folder ID",
        )

    prompt = gr.Textbox(
        label="Enhancement Prompt",
        value=DEFAULT_PROMPT,
        lines=3,
    )

    with gr.Row():
        max_edge = gr.Slider(
            minimum=600,
            maximum=3000,
            value=OUTPUT_MAX_EDGE,
            step=100,
            label="Max Edge (px)",
        )
        grayscale = gr.Checkbox(
            label="Convert to Grayscale (B&W)",
            value=OUTPUT_GRAYSCALE,
        )
        deskew = gr.Checkbox(
            label="Auto Deskew (fix tilted images)",
            value=True,
        )

    with gr.Tabs():
        with gr.Tab("Single Image (Test Prompt)"):
            with gr.Row():
                refresh_images_btn = gr.Button("Load Images from Folder")
                image_selector = gr.Dropdown(
                    label="Select Image",
                    choices=[],
                    interactive=True,
                    allow_custom_value=True,
                )
            with gr.Row():
                single_btn = gr.Button("Test Single Image", variant="primary")
                export_single_btn = gr.DownloadButton("Export Image", variant="secondary")
            single_result = gr.Image(label="Enhanced Result", type="filepath")
            single_status = gr.Textbox(label="Status", interactive=False)

        with gr.Tab("Batch Process"):
            with gr.Row():
                preview_btn = gr.Button("Preview Input Images")
                process_btn = gr.Button(
                    "Process All & Upload", variant="primary"
                )
                export_batch_btn = gr.DownloadButton("Export All as ZIP", variant="secondary")
            preview_gallery = gr.Gallery(
                label="Input Preview", columns=5, height=200
            )
            result_gallery = gr.Gallery(
                label="Enhanced Results", columns=5, height=300
            )
            batch_status = gr.Textbox(label="Status", interactive=False)

    auth_btn.click(authenticate_drive, outputs=[drive_status])
    load_btn.click(load_folders, outputs=[input_folder, folder_msg])
    refresh_images_btn.click(
        list_images_in_folder,
        inputs=[input_folder],
        outputs=[image_selector, single_status],
    )
    preview_btn.click(
        refresh_preview,
        inputs=[input_folder],
        outputs=[preview_gallery, batch_status],
    )
    single_btn.click(
        process_single,
        inputs=[input_folder, output_folder, image_selector, prompt, max_edge, grayscale, deskew],
        outputs=[single_result, single_status],
    )
    process_btn.click(
        process_batch,
        inputs=[input_folder, output_folder, prompt, max_edge, grayscale, deskew],
        outputs=[result_gallery, batch_status],
    )
    export_single_btn.click(
        export_single,
        inputs=[single_result],
        outputs=export_single_btn,
    )
    export_batch_btn.click(
        export_all_batch,
        outputs=export_batch_btn,
    )

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
