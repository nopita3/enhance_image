import base64
import io
import json
import mimetypes
import os
import shutil
import tempfile
import uuid

from PIL import Image
from google import genai
from google.genai import types
from google.genai.errors import ServerError

from services.database import (
    get_file_map,
    insert_batch_files,
    insert_batch_history,
    update_file_status,
)

mimetypes.init()

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB Gemini limit
MAX_RETRIES = 3
RETRY_BASE_DELAY = 10


def _guess_mime(path):
    _ext_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
    }
    ext = os.path.splitext(path)[1].lower()
    if ext in _ext_map:
        return _ext_map[ext]
    mime, _ = mimetypes.guess_type(path)
    return mime or "image/png"


def _ascii_safe_path(image_path):
    """Return the original path if filename is ASCII, otherwise copy to a temp ASCII filename."""
    basename = os.path.basename(image_path)
    try:
        basename.encode("ascii")
        return image_path, False
    except UnicodeEncodeError:
        ext = os.path.splitext(image_path)[1] or ".bin"
        safe = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4().hex}{ext}")
        shutil.copy2(image_path, safe)
        return safe, True


class GeminiService:
    def __init__(self, api_key, model="gemini-3.1-flash-image-preview"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def enhance_image(self, image_path, prompt):
        size = os.path.getsize(image_path)
        if size > MAX_FILE_SIZE:
            raise ValueError(f"File too large: {size // 1024 // 1024}MB (max 20MB)")

        upload_path, was_copied = _ascii_safe_path(image_path)
        try:
            uploaded_file = self.client.files.upload(file=upload_path, config={"mime_type": _guess_mime(image_path)})
        finally:
            if was_copied:
                os.remove(upload_path)

        response = self.client.models.generate_content(
            model=self.model,
            contents=[uploaded_file, prompt],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
                image_config=types.ImageConfig(image_size="512"),
            ),
        )

        if response.candidates:
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.data:
                    return part.inline_data.data, part.inline_data.mime_type

        return None, None

    def submit_batch(self, image_paths, prompt, progress_callback=None):
        total = len(image_paths)
        uploaded_files = []

        # Phase 1: Upload images to Gemini file storage
        if progress_callback:
            progress_callback(0, total, phase="uploading")

        for i, image_path in enumerate(image_paths):
            size = os.path.getsize(image_path)
            if size > MAX_FILE_SIZE:
                raise ValueError(f"File too large: {os.path.basename(image_path)} ({size // 1024 // 1024}MB, max 20MB)")
            upload_path, was_copied = _ascii_safe_path(image_path)
            try:
                uploaded = self.client.files.upload(file=upload_path, config={"mime_type": _guess_mime(image_path)})
            finally:
                if was_copied:
                    os.remove(upload_path)
            uploaded_files.append({
                "path": image_path,
                "original_name": os.path.basename(image_path),
                "file_uri": uploaded.uri,
                "mime_type": uploaded.mime_type,
            })
            if progress_callback:
                progress_callback(i + 1, total, phase="uploading")

        # Phase 2: Build JSONL (OpenAI /v1/chat/completions format) and submit batch job
        if progress_callback:
            progress_callback(0, total, phase="submitting")

        batch_requests = []
        for i, uf in enumerate(uploaded_files):
            request_entry = {
                "custom_id": f"session_{i+1}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": uf["file_uri"],
                                    },
                                },
                            ],
                        }
                    ],
                },
            }
            batch_requests.append(request_entry)

        jsonl_path = os.path.join(tempfile.gettempdir(), "gemini_batch_input.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for req in batch_requests:
                f.write(json.dumps(req, ensure_ascii=True) + "\n")

        batch_file = self.client.files.upload(file=jsonl_path, config={"mime_type": "application/jsonl"})

        batch_job = self.client.batches.create(
            model=f"models/{self.model}",
            src=batch_file.name,
        )
        batch_id = batch_job.name

        if progress_callback:
            progress_callback(total, total, phase="submitting")

        try:
            insert_batch_history(batch_id, self.model, total)
            insert_batch_files(batch_id, uploaded_files)
        except Exception:
            pass

        try:
            os.remove(jsonl_path)
        except OSError:
            pass

        return batch_id

    def check_batch(self, batch_id):
        try:
            batch_job = self.client.batches.get(name=batch_id)
        except Exception as e:
            err_str = str(e)
            if "404" in err_str or "not found" in err_str.lower():
                return {"status": "NOT_FOUND", "state_detail": "", "error_message": err_str}
            return {"status": "ERROR", "state_detail": "", "error_message": err_str}

        state = batch_job.state.name if hasattr(batch_job.state, "name") else str(batch_job.state)

        if state in ("JOB_SUCCEEDED", "SUCCEEDED", "ACTIVE"):
            return {"status": "SUCCEEDED", "state_detail": state, "error_message": ""}

        if state in ("JOB_FAILED", "FAILED"):
            error_msg = getattr(batch_job, "error", "Unknown batch error")
            return {"status": "FAILED", "state_detail": state, "error_message": str(error_msg)}

        return {"status": "PROCESSING", "state_detail": state, "error_message": ""}

    def retrieve_batch(self, batch_id, grayscale=True, progress_callback=None):
        file_map = get_file_map(batch_id)
        if not file_map:
            raise FileNotFoundError(
                f"No local metadata found for batch {batch_id}. "
                "Results can only be retrieved from the same session that submitted the job."
            )

        total = len(file_map)

        status_info = self.check_batch(batch_id)
        if status_info["status"] != "SUCCEEDED":
            return [], f"Batch status: {status_info['status']} — {status_info['state_detail']}"

        batch_job = self.client.batches.get(name=batch_id)
        if progress_callback:
            progress_callback(0, total, phase="downloading")

        output_file = getattr(batch_job, "output_file", None) or getattr(batch_job, "dest", None)
        if output_file is None:
            return [], "No output file found for this batch job."

        result_file = self.client.files.download(file=output_file)
        result_text = result_file.decode("utf-8") if isinstance(result_file, bytes) else result_file.text

        results_map = {}
        for line in result_text.strip().split("\n"):
            if not line:
                continue
            entry = json.loads(line)
            results_map[entry.get("custom_id", "")] = entry

        results = []
        for custom_id in sorted(file_map.keys(), key=lambda x: int(x.split("_")[1])):
            input_path = file_map[custom_id]
            entry = results_map.get(custom_id)

            if not entry:
                results.append({"input": input_path, "error": "No result in batch output", "success": False})
                update_file_status(batch_id, custom_id, "FAILED", "No result in batch output")
                continue

            try:
                if "error" in entry:
                    results.append({"input": input_path, "error": str(entry["error"]), "success": False})
                    update_file_status(batch_id, custom_id, "FAILED", str(entry["error"]))
                    continue

                response = entry.get("response", {})
                if "error" in response:
                    results.append({"input": input_path, "error": str(response["error"]), "success": False})
                    update_file_status(batch_id, custom_id, "FAILED", str(response["error"]))
                    continue

                choices = response.get("choices", [])
                image_data = None
                mime_type = None

                if choices:
                    message = choices[0].get("message", {})
                    content = message.get("content", "")

                    if isinstance(content, list):
                        for part in content:
                            if part.get("type") == "image_url":
                                img_url = part.get("image_url", {}).get("url", "")
                                if img_url.startswith("data:"):
                                    header, b64 = img_url.split(",", 1)
                                    mime_type = header.split(";")[0].split(":")[1]
                                    image_data = base64.b64decode(b64)
                                    break
                    elif isinstance(content, str) and content.startswith("data:"):
                        header, b64 = content.split(",", 1)
                        mime_type = header.split(";")[0].split(":")[1]
                        image_data = base64.b64decode(b64)

                if image_data:
                    image_data, mime_type = postprocess_image(image_data, grayscale)
                    ext = _mime_to_ext(mime_type)
                    results.append({"input": input_path, "data": image_data, "ext": ext, "success": True})
                    update_file_status(batch_id, custom_id, "SUCCESS")
                else:
                    results.append({"input": input_path, "error": "No image in response", "success": False})
                    update_file_status(batch_id, custom_id, "FAILED", "No image in response")
            except Exception as e:
                results.append({"input": input_path, "error": str(e), "success": False})
                update_file_status(batch_id, custom_id, "FAILED", str(e))

            if progress_callback:
                idx = int(custom_id.split("_")[1])
                progress_callback(idx, total, phase="downloading")

        ok = sum(1 for r in results if r["success"])
        summary = f"Batch {batch_id}: {ok}/{total} images retrieved."
        return results, summary


def _mime_to_ext(mime_type):
    mapping = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
    }
    return mapping.get(mime_type, ".png")


def postprocess_image(image_data, grayscale):
    img = Image.open(io.BytesIO(image_data))

    if grayscale:
        img = img.convert("L")

    buf = io.BytesIO()
    fmt = "PNG" if grayscale else "JPEG"
    img.save(buf, format=fmt)
    return buf.getvalue(), "image/png" if grayscale else "image/jpeg"
