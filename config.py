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
OUTPUT_GRAYSCALE = os.getenv("OUTPUT_GRAYSCALE", "true").lower() == "true"

PROMPT_LIBRARY = {
    "Academic Publication": (
        "Enhance this image for academic publication: remove noise and grain while "
        "preserving fine details, apply gentle smoothing to reduce artifacts, produce "
        "a clean professional result suitable for journal and paper print, keep the "
        "original composition intact, improve sharpness and clarity for readability, "
        "correct any skew or tilt to make the image perfectly aligned and straight."
    ),
    "Line Graph / Chart": (
        "Enhance this line graph or chart for publication: sharpen all lines and data "
        "points, make axis labels and legends crisp and readable, remove noise and "
        "compression artifacts, ensure consistent line weights, improve contrast "
        "between different data series, keep colors accurate."
    ),
    "Microscopy / Cell Photo": (
        "Enhance this microscopy image: sharpen cell boundaries and membrane edges, "
        "reduce background noise while preserving fine cellular structures, improve "
        "contrast between cells and substrate, maintain accurate color representation "
        "of stained samples, remove sensor noise and hot pixels."
    ),
    "Old Document Scan": (
        "Enhance this scanned document: correct any skew or rotation, increase text "
        "contrast and clarity, remove scan artifacts and paper texture noise, "
        "sharpen text edges for readability, clean up background while preserving "
        "handwritten notes and stamps, produce a clean black-and-white result."
    ),
    "Photo Enhancement": (
        "Enhance this photograph: improve overall sharpness and clarity, correct "
        "color balance and exposure, reduce noise while preserving natural texture, "
        "enhance detail in shadows and highlights, produce a vibrant but natural-"
        "looking result, maintain original composition and cropping."
    ),
}
