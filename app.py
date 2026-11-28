"""
Industrial Surface Defect Inspection - Gradio web app.

Reuses the original project's pieces unchanged:
  * DefectCNN architecture from cnn_pytorch.py
  * trained checkpoint models_python/neu_defect_cnn_pytorch.pth
  * preprocessing identical to predict_image.py / gui_predict.py:
        img.convert("RGB") -> Grayscale(1) -> Resize((64, 64)) -> ToTensor()

Every prediction shown comes from a forward pass of the trained model.
"""
from pathlib import Path

import os
import gradio as gr
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from cnn_pytorch import DefectCNN

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models_python" / "neu_defect_cnn_pytorch.pth"
SAMPLES_DIR = ROOT / "samples"
IMAGE_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------------------------------
# Model loading (safe: weights_only=True only unpickles tensors/primitives)
# --------------------------------------------------------------------------
if not CHECKPOINT.is_file():
    raise FileNotFoundError(f"Trained checkpoint not found: {CHECKPOINT}")

_checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
CLASS_NAMES = list(_checkpoint["class_names"])
MODEL = DefectCNN(num_classes=len(CLASS_NAMES)).to(DEVICE)
MODEL.load_state_dict(_checkpoint["model_state_dict"])
MODEL.eval()

# Same transform as the original project (no normalisation).
TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


# --------------------------------------------------------------------------
# Sample images: real NEU-DET *test-split* images, one per class.
# The true class is the filename prefix (e.g. "crazing_125.jpg" -> crazing).
# --------------------------------------------------------------------------
def load_samples():
    samples = []
    for cls in CLASS_NAMES:
        matches = sorted(SAMPLES_DIR.glob(f"{cls}_*.jpg"))
        if matches:
            samples.append((str(matches[0]), cls))
    return samples


SAMPLES = load_samples()


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def run_model(image: Image.Image):
    """Return a {class_name: softmax probability} dict from the real model."""
    tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(MODEL(tensor), dim=1)[0].cpu().tolist()
    return dict(zip(CLASS_NAMES, probabilities))


def result_card(probs: dict, true_class: str | None = None) -> str:
    top = max(probs, key=probs.get)
    conf = probs[top] * 100
    html = (
        '<div class="result-card">'
        '<div class="result-kicker">PREDICTED DEFECT</div>'
        f'<div class="result-class">{pretty(top)}</div>'
        f'<div class="result-conf">Model confidence score: {conf:.2f}%</div>'
    )
    if true_class is not None:
        ok = top == true_class
        cls = "match-ok" if ok else "match-bad"
        verdict = "matches" if ok else "does not match"
        html += (
            f'<div class="truth {cls}">Dataset label: {pretty(true_class)} '
            f'&mdash; prediction {verdict}</div>'
        )
    html += "</div>"
    return html


EMPTY_CARD = (
    '<div class="result-card empty">Upload an image or click a sample '
    "to see the model's prediction.</div>"
)


def predict_uploaded(image):
    """Handler for user-uploaded images."""
    if image is None:
        gr.Warning("Please upload a steel surface image first.")
        return EMPTY_CARD, None
    try:
        probs = run_model(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        gr.Warning(f"Could not process that image: {exc}")
        return EMPTY_CARD, None
    return result_card(probs), probs


def predict_sample(evt: gr.SelectData):
    """Handler for clicking a sample thumbnail."""
    path, true_class = SAMPLES[evt.index]
    with Image.open(path) as img:
        image = img.convert("RGB")
    probs = run_model(image)
    return image, result_card(probs, true_class), probs


def clear_all():
    return None, EMPTY_CARD, None


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
CSS = """
.gradio-container {max-width: 1080px !important; margin: auto;}
.hero {background: linear-gradient(135deg,#142a44 0%,#1f4e79 100%);
       color: #fff; padding: 26px 30px; border-radius: 14px; margin-bottom: 8px;}
.hero h1 {margin: 0 0 6px 0; font-size: 1.7rem; letter-spacing: .5px; color:#fff;}
.hero p {margin: 0; color: #c7d8e8; font-size: .95rem;}
.badges span {display:inline-block; background: rgba(255,255,255,.14);
       padding: 3px 11px; border-radius: 999px; margin: 12px 6px 0 0;
       font-size: .78rem; color:#fff;}
.result-card {border: 1px solid #d8e2ec; border-radius: 12px; padding: 18px 20px;
       background: #f7fafc;}
.result-card.empty {color: #64748b; text-align:center; padding: 26px 20px;}
.result-kicker {font-size: .72rem; letter-spacing: 1.2px; color: #64748b; font-weight: 700;}
.result-class {font-size: 1.9rem; font-weight: 800; color: #1f4e79; margin: 4px 0;}
.result-conf {color: #475569; font-size: .95rem;}
.truth {margin-top: 10px; font-size: .88rem; font-weight: 600;}
.match-ok {color: #1b7f4f;} .match-bad {color: #b45309;}
.note {color: #64748b; font-size: .82rem;}
"""

with gr.Blocks(title="Industrial Surface Defect Inspection") as demo:
    gr.HTML(
        '<div class="hero"><h1>Industrial Surface Defect Inspection</h1>'
        "<p>A custom PyTorch CNN that classifies steel surface defects "
        "from the NEU-DET dataset.</p>"
        '<div class="badges"><span>PyTorch</span><span>6 defect classes</span>'
        "<span>37,126 parameters</span><span>86.30% test accuracy (270 images)</span></div></div>"
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            image_in = gr.Image(
                label="Steel surface image",
                type="pil",
                sources=["upload", "clipboard"],
                height=330,
            )
            with gr.Row():
                predict_btn = gr.Button("Predict defect", variant="primary")
                clear_btn = gr.Button("Clear")

            gr.Markdown("### Try Sample Images")
            gr.Markdown(
                "Real images from the NEU-DET **test split** (not used for training). "
                "Click one to run the model instantly."
            )
            gallery = gr.Gallery(
                value=[(p, pretty(c)) for p, c in SAMPLES],
                columns=3,
                rows=2,
                height="auto",
                object_fit="cover",
                allow_preview=False,
                show_label=False,
                interactive=False,
            )

        with gr.Column(scale=5):
            result_html = gr.HTML(EMPTY_CARD)
            probs_out = gr.Label(
                label="Class probabilities (softmax model confidence scores)",
                num_top_classes=len(CLASS_NAMES),
            )
            gr.Markdown(
                "Probabilities are softmax outputs of the trained model. They are "
                "confidence scores, not guaranteed certainty. This is a "
                "64×64 grayscale image-level classification prototype.",
                elem_classes="note",
            )

    # Wiring: uploading or pressing the button runs the model on the input image;
    # clicking a sample loads it into the input box and runs the model.
    image_in.upload(predict_uploaded, image_in, [result_html, probs_out])
    predict_btn.click(predict_uploaded, image_in, [result_html, probs_out])
    gallery.select(predict_sample, None, [image_in, result_html, probs_out])
    clear_btn.click(clear_all, None, [image_in, result_html, probs_out])

if __name__ == "__main__":
    demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)
