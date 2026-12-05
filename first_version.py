import gradio as gr
from PIL import Image, ImageOps
from transformers import pipeline

# Optional: lets the app open iPhone photos (HEIC/HEIF) if pillow-heif is installed
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

# Pre-trained model from the Hugging Face Hub (ViT, 6 classes:
# cardboard, glass, metal, paper, plastic, trash).
# Alternative with 12 classes: "watersplash/waste-classification"
MODEL_ID = "yangy50/garbage-classification"
LOW_CONFIDENCE = 0.60  # below this score, warn the user

classifier = pipeline("image-classification", model=MODEL_ID, top_k=6)


def load_image(path):
    """Open any image file. Tries Pillow first (JPG, PNG, WebP, GIF, BMP,
    AVIF...), then pillow-heif (HEIC/HEIF/AVIF) as a fallback."""
    try:
        image = Image.open(path)
        image.load()
        return image
    except Exception:
        import pillow_heif

        heif = pillow_heif.read_heif(path)
        return Image.frombytes(heif.mode, heif.size, heif.data, "raw")


def to_rgb(image):
    """Accept any image type (PNG with transparency, grayscale, CMYK,
    palette, GIF, phone photos with EXIF rotation...) and return plain RGB."""
    image = ImageOps.exif_transpose(image)  # fix phone photo orientation
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def classify(path):
    if path is None:
        return {}, "Please add a photo of a waste item."
    try:
        image = to_rgb(load_image(path))
        preds = classifier(image)
    except Exception as e:
        return {}, f"❌ Could not process this image: {type(e).__name__}"

    scores = {p["label"]: float(p["score"]) for p in preds}
    best_label, best_score = max(scores.items(), key=lambda kv: kv[1])

    if best_score < LOW_CONFIDENCE:
        note = (
            f"⚠️ Low confidence ({best_score:.0%}). The model is unsure: "
            "please check by hand before throwing it away."
        )
    else:
        note = f"✅ Most likely: **{best_label}** ({best_score:.0%})."
    return scores, note


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(
        type="filepath",
        label="Photo of the waste item",
        sources=["upload", "webcam", "clipboard"],
    ),
    outputs=[
        gr.Label(num_top_classes=6, label="Predicted category"),
        gr.Markdown(),
    ],
    title="♻️ Waste Sorting from a Photo",
    description=(
        "Upload or take a photo of a waste item (cardboard, glass, metal, "
        "paper, plastic, or other). The model suggests a sorting category. "
        "Built as a sorting aid for a city, a school or a residence; it can be "
        "wrong on dirty, crushed or mixed-material items."
    ),
)

if __name__ == "__main__":
    demo.launch()
