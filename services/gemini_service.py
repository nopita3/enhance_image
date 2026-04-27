import base64
import io
import json
import mimetypes
import os
import tempfile
import time

from PIL import Image
from google import genai
from google.genai import types

mimetypes.init()

BATCH_META_DIR = os.path.join(tempfile.gettempdir(), "gemini_enhancer_meta")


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


class GeminiService:
    def __init__(self, api_key, model="gemini-3.1-flash-image-preview"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def enhance_image(self, image_path, prompt):
        uploaded_file = self.client.files.upload(file=image_path, config={"mime_type": _guess_mime(image_path)})

        response = self.client.models.generate_content(
            model=self.model,
            contents=[uploaded_file, prompt],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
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
        print(f"[DEBUG] submit_batch called: {total} images, model={self.model}")

        # Phase 1: Upload images to Gemini file storage
        print(f"[DEBUG] Phase 1: Uploading {total} images to Gemini file storage...")
        if progress_callback:
            progress_callback(0, total, phase="uploading")

        for i, image_path in enumerate(image_paths):
            print(f"[DEBUG]   Uploading [{i+1}/{total}]: {os.path.basename(image_path)}")
            uploaded = self.client.files.upload(file=image_path, config={"mime_type": _guess_mime(image_path)})
            print(f"[DEBUG]   -> uri={uploaded.uri}, mime={uploaded.mime_type}")
            uploaded_files.append({
                "path": image_path,
                "file_uri": uploaded.uri,
                "mime_type": uploaded.mime_type,
            })
            if progress_callback:
                progress_callback(i + 1, total, phase="uploading")

        # Phase 2: Build JSONL (OpenAI /v1/chat/completions format) and submit batch job
        print(f"[DEBUG] Phase 2: Building JSONL (OpenAI format) with {total} requests...")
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
                f.write(json.dumps(req) + "\n")
        print(f"[DEBUG]   JSONL written to {jsonl_path} ({len(batch_requests)} entries)")

        print(f"[DEBUG]   Uploading JSONL file to Gemini...")
        batch_file = self.client.files.upload(file=jsonl_path, config={"mime_type": "application/jsonl"})
        print(f"[DEBUG]   JSONL uploaded: name={batch_file.name}")

        print(f"[DEBUG]   Creating batch job with model={self.model}...")
        batch_job = self.client.batches.create(
            model=f"models/{self.model}",
            src=batch_file.name,
        )
        batch_id = batch_job.name
        print(f"[DEBUG]   Batch job created: ID={batch_id}, state={batch_job.state}")

        if progress_callback:
            progress_callback(total, total, phase="submitting")

        # Save metadata for later retrieval
        self._save_batch_meta(batch_id, uploaded_files, prompt)

        # Clean up temp JSONL
        try:
            os.remove(jsonl_path)
        except OSError:
            pass

        return batch_id

    def _save_batch_meta(self, batch_id, uploaded_files, prompt):
        os.makedirs(BATCH_META_DIR, exist_ok=True)
        file_map = {}
        for i, uf in enumerate(uploaded_files):
            custom_id = f"session_{i+1}"
            file_map[custom_id] = uf["path"]
        meta = {
            "batch_id": batch_id,
            "model": self.model,
            "prompt": prompt,
            "create_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "file_map": file_map,
        }
        safe_name = batch_id.replace("/", "_")
        meta_path = os.path.join(BATCH_META_DIR, f"{safe_name}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[DEBUG]   Metadata saved to {meta_path}")

    def check_batch(self, batch_id):
        try:
            batch_job = self.client.batches.get(name=batch_id)
        except Exception as e:
            err_str = str(e)
            if "404" in err_str or "not found" in err_str.lower():
                return {"status": "NOT_FOUND", "state_detail": "", "error_message": err_str}
            return {"status": "ERROR", "state_detail": "", "error_message": err_str}

        state = batch_job.state.name if hasattr(batch_job.state, "name") else str(batch_job.state)
        print(f"[DEBUG] check_batch: {batch_id} state={state}")

        if state in ("JOB_SUCCEEDED", "SUCCEEDED", "ACTIVE"):
            return {"status": "SUCCEEDED", "state_detail": state, "error_message": ""}

        if state in ("JOB_FAILED", "FAILED"):
            error_msg = getattr(batch_job, "error", "Unknown batch error")
            return {"status": "FAILED", "state_detail": state, "error_message": str(error_msg)}

        return {"status": "PROCESSING", "state_detail": state, "error_message": ""}

    def retrieve_batch(self, batch_id, max_edge=1200, grayscale=True, progress_callback=None):
        safe_name = batch_id.replace("/", "_")
        meta_path = os.path.join(BATCH_META_DIR, f"{safe_name}.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"No local metadata found for batch {batch_id}. "
                "Results can only be retrieved from the same session that submitted the job."
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        file_map = meta["file_map"]
        total = len(file_map)

        # Verify batch is complete
        status_info = self.check_batch(batch_id)
        if status_info["status"] != "SUCCEEDED":
            return [], f"Batch status: {status_info['status']} — {status_info['state_detail']}"

        # Download results
        batch_job = self.client.batches.get(name=batch_id)
        print(f"[DEBUG] retrieve_batch: downloading results for {batch_id}")
        if progress_callback:
            progress_callback(0, total, phase="downloading")

        output_file = getattr(batch_job, "output_file", None) or getattr(batch_job, "dest", None)
        if output_file is None:
            return [], "No output file found for this batch job."

        result_file = self.client.files.download(file=output_file)
        result_text = result_file.decode("utf-8") if isinstance(result_file, bytes) else result_file.text
        print(f"[DEBUG]   Downloaded result: {len(result_text)} bytes")

        # Parse results
        results_map = {}
        for line in result_text.strip().split("\n"):
            if not line:
                continue
            entry = json.loads(line)
            results_map[entry.get("custom_id", "")] = entry
        print(f"[DEBUG]   Parsed {len(results_map)} result entries")

        results = []
        for custom_id in sorted(file_map.keys(), key=lambda x: int(x.split("_")[1])):
            input_path = file_map[custom_id]
            entry = results_map.get(custom_id)

            if not entry:
                print(f"[DEBUG]   MISSING result for {custom_id}")
                results.append({"input": input_path, "error": "No result in batch output", "success": False})
                continue

            try:
                if "error" in entry:
                    results.append({"input": input_path, "error": str(entry["error"]), "success": False})
                    continue

                response = entry.get("response", {})
                if "error" in response:
                    results.append({"input": input_path, "error": str(response["error"]), "success": False})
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
                    image_data, mime_type = postprocess_image(image_data, max_edge, grayscale)
                    ext = _mime_to_ext(mime_type)
                    print(f"[DEBUG]   OK {custom_id}: {len(image_data)} bytes, {mime_type}")
                    results.append({"input": input_path, "data": image_data, "ext": ext, "success": True})
                else:
                    print(f"[DEBUG]   NO IMAGE in response for {custom_id}")
                    results.append({"input": input_path, "error": "No image in response", "success": False})
            except Exception as e:
                print(f"[DEBUG]   PARSE ERROR for {custom_id}: {e}")
                results.append({"input": input_path, "error": str(e), "success": False})

            if progress_callback:
                idx = int(custom_id.split("_")[1])
                progress_callback(idx, total, phase="downloading")

        ok = sum(1 for r in results if r["success"])
        print(f"[DEBUG] retrieve_batch done: {ok}/{total} successful")
        summary = f"Batch {batch_id}: {ok}/{total} images retrieved."
        return results, summary


def load_batch_meta(batch_id):
    safe_name = batch_id.replace("/", "_")
    meta_path = os.path.join(BATCH_META_DIR, f"{safe_name}.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _mime_to_ext(mime_type):
    mapping = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
    }
    return mapping.get(mime_type, ".png")


def postprocess_image(image_data, max_edge, grayscale):
    img = Image.open(io.BytesIO(image_data))

    if grayscale:
        img = img.convert("L")

    w, h = img.size
    longest = max(w, h)
    if longest > 0 and longest != max_edge:
        scale = max_edge / longest
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    buf = io.BytesIO()
    fmt = "PNG" if grayscale else "JPEG"
    img.save(buf, format=fmt)
    return buf.getvalue(), "image/png" if grayscale else "image/jpeg"
