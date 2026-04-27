import os
from dotenv import load_dotenv

load_dotenv()


GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-image-preview")
DEFAULT_PROMPT = os.getenv(
    "DEFAULT_PROMPT",
    "Enhance this image for academic publication: remove noise and grain while "
    "preserving fine details, apply gentle smoothing to reduce artifacts, produce "
    "a clean professional result suitable for journal and paper print, keep the "
    "original composition intact, improve sharpness and clarity for readability, "
    "correct any skew or tilt to make the image perfectly aligned and straight.",
)
OUTPUT_MAX_EDGE = int(os.getenv("OUTPUT_MAX_EDGE", "300"))
OUTPUT_GRAYSCALE = os.getenv("OUTPUT_GRAYSCALE", "true").lower() == "true"
