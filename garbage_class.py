import base64
import inspect
import math
import random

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


# ---------------------------------------------------------------------------
# Design: warm paper, topographic lines, embossed serif wordmark,
# paper airplanes in the footer that gather around the cursor.
# ---------------------------------------------------------------------------

PAPER = "#f3f1ec"      # page background
SAND = "#e7e2d9"       # footer background
INK = "#2a2520"        # main text
MUTED = "#7a7066"      # secondary text
RUST = "#a8462b"       # accent
LINE = "#e0dad0"       # borders


def svg_data_uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def topo_svg(width=1400, height=800, seed=11):
    """Draw faint topographic contour lines (nested, wobbly rings)."""
    rng = random.Random(seed)
    paths = []
    for _ in range(7):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        waves = [(k, rng.uniform(0.04, 0.13), rng.uniform(0, 2 * math.pi)) for k in (2, 3, 5)]
        step = rng.uniform(18, 30)
        for ring in range(1, rng.randint(7, 13)):
            radius = ring * step
            points = []
            for j in range(64):
                t = 2 * math.pi * j / 64
                wobble = 1 + sum(a * math.sin(k * t + p + ring * 0.18) for k, a, p in waves)
                points.append(f"{cx + radius * wobble * math.cos(t):.0f},"
                              f"{cy + radius * wobble * 0.8 * math.sin(t):.0f}")
            paths.append(f'<path d="M{" L".join(points)} Z"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="xMidYMid slice"><g fill="none" stroke="#c4b3a0" '
        f'stroke-width="0.8" stroke-opacity="0.45">{"".join(paths)}</g></svg>'
    )


GRAIN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="220" height="220">'
    '<filter id="n"><feTurbulence type="fractalNoise" baseFrequency="0.9" '
    'numOctaves="3" stitchTiles="stitch"/>'
    '<feColorMatrix values="0 0 0 0 0.35  0 0 0 0 0.3  0 0 0 0 0.25  0 0 0 0.55 0"/>'
    '</filter><rect width="100%" height="100%" filter="url(#n)" opacity="0.35"/></svg>'
)

# A small folded paper airplane, used as the logo mark.
PLANE_MARK = (
    '<svg class="ti-mark" viewBox="0 0 40 24" aria-hidden="true">'
    '<polygon points="0,2 40,12 11,12" fill="currentColor"/>'
    '<polygon points="0,22 40,12 11,12" fill="currentColor" opacity="0.72"/>'
    '<polygon points="11,12 40,12 7,16" fill="currentColor" opacity="0.45"/></svg>'
)

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500&display=swap');

:root {{ --ti-serif: 'Newsreader', Georgia, 'Times New Roman', serif; }}

body, gradio-app, .gradio-container {{ background: {PAPER} !important; }}
.gradio-container {{ max-width: 100% !important; padding: 0 !important; margin: 0 !important; color: {INK}; }}
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain {{ padding: 0 !important; max-width: 100% !important; }}
footer {{ display: none !important; }}   /* hide the default Gradio footer */

.ti-raw, .ti-raw > div {{ padding: 0 !important; border: 0 !important; background: transparent !important; box-shadow: none !important; }}

/* ---------- Top section with topographic lines ---------- */
#ti-top {{
  background: {PAPER} url("{svg_data_uri(topo_svg())}") center / cover no-repeat;
  border-bottom: 1px solid #b9b0a4;
  padding: 0 24px 72px !important;
  gap: 0 !important;
}}
.ti-nav {{
  display: flex; align-items: center; justify-content: space-between;
  max-width: 1160px; margin: 0 auto; padding: 18px 0;
}}
.ti-brand {{ display: flex; align-items: center; gap: 10px; color: {INK} !important;
  text-decoration: none !important; font-family: var(--ti-serif); font-size: 26px; letter-spacing: -0.01em; }}
.ti-mark {{ width: 30px; height: 18px; color: {INK}; }}
.ti-links {{ display: flex; gap: 30px; }}
.ti-links a {{ color: {INK} !important; text-decoration: none !important; font-size: 14px; }}
.ti-links a:hover {{ color: {RUST} !important; }}
.ti-cta {{ background: {RUST}; color: #fff !important; text-decoration: none !important;
  font-size: 14px; padding: 9px 14px; border-radius: 4px; transition: background .2s; }}
.ti-cta:hover {{ background: #8f3a22; }}

.ti-hero {{ max-width: 760px; margin: 72px auto 64px; text-align: center; }}
.ti-eyebrow {{ color: {RUST}; font-size: 12px; letter-spacing: .12em; text-transform: uppercase; }}
.ti-hero h1 {{ font-family: var(--ti-serif) !important; font-weight: 400 !important;
  font-size: clamp(2.6rem, 6vw, 4.4rem) !important; line-height: 1.02 !important;
  letter-spacing: -0.02em; margin: 14px 0 18px !important; color: {INK} !important; }}
.ti-hero p {{ color: {MUTED} !important; font-size: 16px; line-height: 1.6; max-width: 600px; margin: 0 auto !important; }}

/* ---------- App panel ---------- */
#ti-app {{ max-width: 1160px; margin: 56px auto 0; width: 100%; gap: 20px; }}
#ti-app > .column {{ background: rgba(251, 250, 247, .88); backdrop-filter: blur(3px);
  border: 1px solid {LINE}; border-radius: 14px; padding: 16px; }}
#ti-app .block {{ background: transparent; }}
#ti-app > #ti-side {{ background: transparent; border: 0; backdrop-filter: none; padding: 16px 12px 16px 0; }}
#ti-note {{ font-size: 15px; color: {INK}; padding: 4px 6px; }}

.ti-steps {{ display: flex; flex-direction: column; gap: 22px; margin: 0; }}
.ti-side-title {{ font-family: var(--ti-serif); font-size: 26px; letter-spacing: -0.01em;
  color: {INK}; margin: 0 0 18px; }}
.ti-step {{ border-top: 1px solid #c9bfb2; padding-top: 14px; }}
.ti-step b {{ display: block; color: {RUST}; font-size: 12px; letter-spacing: .1em; font-weight: 500; }}
.ti-step h3 {{ font-family: var(--ti-serif) !important; font-weight: 400 !important; font-size: 22px !important;
  margin: 6px 0 !important; color: {INK} !important; }}
.ti-step p {{ color: {MUTED} !important; font-size: 14px; line-height: 1.55; margin: 0 !important; }}

/* ---------- Footer: sand paper, link columns, embossed wordmark ---------- */
#ti-footer {{
  position: relative; overflow: hidden;
  background: {SAND} url("{svg_data_uri(GRAIN_SVG)}");
  padding: 32px 24px 0; color: {INK};
}}
.ti-top-btn {{ display: block; width: 148px; height: 36px; margin: 0 auto 64px; border-radius: 999px;
  background: radial-gradient(ellipse at 40% 40%, #8d8074, #5d5248 70%);
  box-shadow: inset 0 1px 2px rgba(255,255,255,.25), 0 2px 6px rgba(60,45,30,.25);
  color: #efe9e0 !important; text-decoration: none !important; font-size: 13px; line-height: 36px; text-align: center;
  position: relative; z-index: 3; transition: transform .2s; }}
.ti-top-btn:hover {{ transform: translateY(-2px); }}
.ti-fgrid {{ position: relative; z-index: 3; max-width: 820px; margin: 0 auto;
  display: grid; grid-template-columns: 1.6fr 1fr 1fr 1fr; gap: 24px; }}
.ti-copy {{ color: {RUST}; font-size: 12px; letter-spacing: .06em; text-transform: uppercase; }}
.ti-tag {{ color: {MUTED}; font-size: 13px; line-height: 1.45; margin-top: 26px; }}
.ti-fcol h4 {{ font-size: 14px !important; font-weight: 500 !important; margin: 0 0 14px !important; color: {INK} !important; }}
.ti-fcol a, .ti-fcol span {{ display: block; color: {MUTED} !important; text-decoration: none !important;
  font-size: 14px; margin-bottom: 9px; }}
.ti-fcol a:hover {{ color: {INK} !important; }}
.ti-fcol, .ti-fcol a, .ti-fcol span {{ text-align: left !important; }}
.ti-fcol a {{ padding: 0 !important; margin-left: 0 !important; }}

.ti-wordmark {{ position: relative; z-index: 1; display: flex; align-items: flex-end; justify-content: center;
  gap: 2vw; margin-top: 48px; line-height: .8; white-space: nowrap; user-select: none; }}
.ti-wordmark span {{ font-family: var(--ti-serif); font-size: clamp(5rem, 19vw, 17rem); letter-spacing: -0.02em;
  color: #e4dfd5; transform: translateY(14%);
  text-shadow: -1px -1px 1px rgba(90,70,50,.28), 1px 1px 1px rgba(255,255,255,.9), 2px 3px 4px rgba(255,255,255,.4); }}
.ti-wordmark svg {{ width: clamp(4rem, 15vw, 13rem); height: auto; color: #e4dfd5 !important; transform: translateY(6%);
  filter: drop-shadow(-1px -1px 1px rgba(90,70,50,.28)) drop-shadow(1px 1px 1px rgba(255,255,255,.9)); }}

.ti-wordmark svg polygon {{ fill: #e4dfd5 !important; }}
.ti-planes {{ position: absolute; inset: 0; z-index: 2; pointer-events: none; }}
.ti-plane {{ position: absolute; left: 0; top: 0; width: 44px; height: 26px; margin: -13px 0 0 -22px;
  filter: drop-shadow(0 6px 5px rgba(70,50,30,.18)); will-change: transform; }}
.ti-plane svg {{ width: 100%; height: 100%; }}

@media (max-width: 760px) {{
  .ti-links {{ display: none; }}
  .ti-fgrid {{ grid-template-columns: 1fr 1fr; }}
}}
"""

# Paper airplanes that drift in the footer and gather around the cursor.
HEAD = """
<script>
(function () {
  var PLANE = '<svg viewBox="0 0 40 24"><polygon points="0,2 40,12 11,12" fill="#fbf9f5"/>' +
    '<polygon points="0,22 40,12 11,12" fill="#ebe5da"/><polygon points="11,12 40,12 7,16" fill="#d6cdbf"/></svg>';
  var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function start() {
    var footer = document.getElementById('ti-footer');
    if (!footer) return false;
    if (footer.dataset.planes) return true;
    footer.dataset.planes = '1';
    var layer = document.createElement('div');
    layer.className = 'ti-planes';
    footer.appendChild(layer);

    var planes = [], N = 9;
    for (var i = 0; i < N; i++) {
      var el = document.createElement('div');
      el.className = 'ti-plane';
      el.innerHTML = PLANE;
      layer.appendChild(el);
      var p = { el: el, hx: 0.06 + 0.88 * i / (N - 1) + (Math.random() - .5) * .05,
                hy: 0.58 + Math.random() * 0.32, a: Math.random() * 360,
                s: 0.6 + Math.random() * 0.6, ph: Math.random() * 6.28, x: 0, y: 0 };
      p.x = p.hx * footer.clientWidth; p.y = p.hy * footer.clientHeight;
      planes.push(p);
    }

    var mouse = null;
    footer.addEventListener('pointermove', function (e) {
      if (e.pointerType !== 'mouse') return;
      var r = footer.getBoundingClientRect();
      mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
    });
    footer.addEventListener('pointerleave', function () { mouse = null; });

    function tick(t) {
      var W = footer.clientWidth, H = footer.clientHeight;
      planes.forEach(function (p, i) {
        var tx = p.hx * W, ty = p.hy * H;
        if (!calm) { tx += Math.sin(t / 1600 + p.ph) * 10; ty += Math.cos(t / 1900 + p.ph) * 7; }
        if (mouse && !calm) {
          var ang = p.ph + t / 2600, rad = 46 + i * 10;
          tx = mouse.x + Math.cos(ang) * rad; ty = mouse.y + Math.sin(ang) * rad * 0.6;
        }
        var dx = tx - p.x, dy = ty - p.y;
        p.x += dx * 0.05; p.y += dy * 0.05;
        if (Math.hypot(dx, dy) > 1.5) {
          var target = Math.atan2(dy, dx) * 180 / Math.PI;
          p.a += (((target - p.a + 540) % 360) - 180) * 0.08;
        }
        p.el.style.transform = 'translate(' + p.x + 'px,' + p.y + 'px) rotate(' + p.a + 'deg) scale(' + p.s + ')';
      });
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
    return true;
  }

  var tries = 0, timer = setInterval(function () {
    if (start() || ++tries > 100) clearInterval(timer);
  }, 300);
})();
</script>
"""

HEADER_HTML = f"""
<div class="ti-nav">
  <a class="ti-brand" href="#">{PLANE_MARK}Trash ID</a>
  <nav class="ti-links">
    <a href="#ti-how">How it works</a>
    <a href="#ti-footer">Categories</a>
    <a href="https://huggingface.co/{MODEL_ID}" target="_blank">Model ↗</a>
  </nav>
  <a class="ti-cta" href="#ti-app">Sort an item</a>
</div>
<div class="ti-hero">
  <div class="ti-eyebrow">Waste sorting from a photo</div>
  <h1>Bringing order<br>to waste.</h1>
  <p>Upload or take a photo of a waste item: cardboard, glass, metal, paper,
  plastic, or other. The model suggests a sorting category. Built as a sorting
  aid for a city, a school or a residence; it can be wrong on dirty, crushed or
  mixed-material items.</p>
</div>
"""

STEPS_HTML = """
<div id="ti-how">
<div class="ti-side-title">How it works</div>
<div class="ti-steps">
  <div class="ti-step"><b>01</b><h3>Snap or upload</h3>
    <p>JPG, PNG, WebP, GIF, BMP or iPhone HEIC. Webcam and clipboard work too.</p></div>
  <div class="ti-step"><b>02</b><h3>The model reads it</h3>
    <p>A Vision Transformer scores the photo against six waste categories.</p></div>
  <div class="ti-step"><b>03</b><h3>Sort with care</h3>
    <p>Below 60% confidence we flag it, so you check by hand before it goes in a bin.</p></div>
</div>
</div>
"""

FOOTER_HTML = f"""
<div id="ti-footer">
  <a class="ti-top-btn" href="#">Back to top ↑</a>
  <div class="ti-fgrid">
    <div>
      <div class="ti-copy">© 2026 Trash ID</div>
      <div class="ti-tag">Bringing order<br>to waste.</div>
    </div>
    <div class="ti-fcol"><h4>Categories</h4>
      <span>Cardboard</span><span>Glass</span><span>Metal</span>
      <span>Paper</span><span>Plastic</span><span>Trash</span></div>
    <div class="ti-fcol"><h4>Project</h4>
      <a href="#ti-app">Try it</a><a href="#ti-how">How it works</a>
      <span>AI course project</span></div>
    <div class="ti-fcol"><h4>Resources</h4>
      <a href="https://huggingface.co/{MODEL_ID}" target="_blank">Model card ↗</a>
      <a href="https://www.gradio.app" target="_blank">Gradio ↗</a></div>
  </div>
  <div class="ti-wordmark" aria-hidden="true">{PLANE_MARK.replace('class="ti-mark" ', '')}<span>Trash ID</span></div>
</div>
"""


def build_theme():
    theme = gr.themes.Base(
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_md,
    )
    colors = {
        "body_background_fill": PAPER,
        "body_text_color": INK,
        "body_text_color_subdued": MUTED,
        "background_fill_primary": "#fbfaf7",
        "background_fill_secondary": PAPER,
        "block_background_fill": "#fbfaf7",
        "block_border_color": LINE,
        "border_color_primary": LINE,
        "block_label_background_fill": PAPER,
        "block_label_text_color": MUTED,
        "block_title_text_color": INK,
        "input_background_fill": "#fbfaf7",
        "button_primary_background_fill": RUST,
        "button_primary_background_fill_hover": "#8f3a22",
        "button_primary_text_color": "#ffffff",
        "button_secondary_background_fill": "transparent",
        "button_secondary_background_fill_hover": "#ece7df",
        "button_secondary_text_color": INK,
        "button_secondary_border_color": "#cfc6ba",
        "color_accent": RUST,
        "color_accent_soft": "#f1e4dd",
    }
    # Same colors in dark mode, so the paper look stays consistent.
    for key, value in colors.items():
        for name in (key, key + "_dark"):
            try:
                theme.set(**{name: value})
            except TypeError:
                pass  # this Gradio version has no such variable
    return theme


# Gradio 6 moved theme/css/head from Blocks() to launch(); support both.
STYLE = {"theme": build_theme(), "css": CSS, "head": HEAD}
blocks_params = inspect.signature(gr.Blocks.__init__).parameters
style_in_blocks = "css" in blocks_params
blocks_kwargs = {"title": "Trash ID · Waste Sorting from a Photo"}
if style_in_blocks:
    blocks_kwargs.update(STYLE)
if "fill_width" in blocks_params:
    blocks_kwargs["fill_width"] = True

with gr.Blocks(**blocks_kwargs) as demo:
    with gr.Column(elem_id="ti-top"):
        gr.HTML(HEADER_HTML, elem_classes="ti-raw")
        with gr.Row(elem_id="ti-app", equal_height=False):
            with gr.Column(scale=3, min_width=240, elem_id="ti-side"):
                gr.HTML(STEPS_HTML, elem_classes="ti-raw")
            with gr.Column(scale=5, min_width=300):
                image = gr.Image(
                    type="filepath",
                    label="Photo of the waste item",
                    sources=["upload", "webcam", "clipboard"],
                    height=340,
                )
                with gr.Row():
                    clear_btn = gr.ClearButton(value="Clear")
                    run_btn = gr.Button("Identify item", variant="primary")
            with gr.Column(scale=4, min_width=260):
                label = gr.Label(num_top_classes=6, label="Predicted category")
                note = gr.Markdown("Add a photo to see where it should go.", elem_id="ti-note")
    gr.HTML(FOOTER_HTML, elem_classes="ti-raw")

    run_btn.click(classify, inputs=image, outputs=[label, note])
    image.upload(classify, inputs=image, outputs=[label, note])
    clear_btn.add([image, label, note])

if __name__ == "__main__":
    demo.launch(**({} if style_in_blocks else STYLE))
