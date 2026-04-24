import io
import os

from PIL import Image
from google import genai
from google.genai import types


class GeminiService:
    def __init__(self, api_key, model="gemini-2.0-flash-exp"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def enhance_image(self, image_path, prompt):
        uploaded_file = self.client.files.upload(file=image_path)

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

    def batch_enhance(self, image_paths, prompt, progress_callback=None):
        results = []
        total = len(image_paths)

        for i, image_path in enumerate(image_paths):
            try:
                image_data, mime_type = self.enhance_image(image_path, prompt)
                ext = _mime_to_ext(mime_type)
                results.append(
                    {
                        "input": image_path,
                        "data": image_data,
                        "ext": ext,
                        "success": True,
                    }
                )
            except Exception as e:
                results.append(
                    {"input": image_path, "error": str(e), "success": False}
                )

            if progress_callback:
                progress_callback(i + 1, total)

        return results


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
