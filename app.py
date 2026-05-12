"""
Document Classifier — combined Gradio UI + FastAPI server.
Both run on a single uvicorn process on port 7860.

  Gradio UI : http://localhost:7860/
  API docs  : http://localhost:7860/docs
  Health    : http://localhost:7860/health
  Categories: http://localhost:7860/categories
  Classify  : POST http://localhost:7860/classify
"""

import json
import os

import joblib
import numpy as np
import gradio as gr
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

# ── Model loading (once at startup) ─────────────────────────────────────────

MODEL_PATH      = os.path.join("model", "classifier.pkl")
CATEGORIES_PATH = os.path.join("model", "categories.json")

_pipeline: object   = None
_categories: list   = []
_model_loaded: bool = False


def _load_model() -> None:
    global _pipeline, _categories, _model_loaded
    try:
        _pipeline   = joblib.load(MODEL_PATH)
        with open(CATEGORIES_PATH, encoding="utf-8") as f:
            _categories = json.load(f)
        _model_loaded = True
        print(f"[startup] Model loaded — {len(_categories)} categories.")
    except Exception as exc:
        _model_loaded = False
        print(f"[startup] ERROR loading model: {exc}")


_load_model()


# ── Helper ───────────────────────────────────────────────────────────────────

def _top3(text: str) -> list[dict]:
    """Return the top-3 predicted categories with confidence scores."""
    proba       = _pipeline.predict_proba([text])[0]
    top_indices = np.argsort(proba)[::-1][:3]
    return [
        {"category": _categories[i], "confidence": round(float(proba[i]), 4)}
        for i in top_indices
    ]


# ── FastAPI ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Document Classifier API",
    description="Classify text into one of 8 newsgroup categories.",
    version="1.0.0",
)


class ClassifyRequest(BaseModel):
    text: str


class CategoryScore(BaseModel):
    category:   str
    confidence: float


class ClassifyResponse(BaseModel):
    category:   str
    confidence: float
    top_3:      list[CategoryScore]


@app.get("/health", tags=["meta"])
def health():
    """Liveness probe."""
    return {"status": "healthy", "model_loaded": _model_loaded}


@app.get("/categories", tags=["meta"])
def get_categories():
    """List all categories the model can predict."""
    return {"categories": _categories}


@app.post("/classify", response_model=ClassifyResponse, tags=["inference"])
def classify(request: ClassifyRequest):
    """
    Classify a document and return the top predicted category plus the
    top-3 ranked results with confidence scores.
    """
    text = request.text.strip()

    if not text:
        return JSONResponse(
            status_code=422,
            content={"error": "Field 'text' must not be empty."},
        )

    if not _model_loaded:
        return JSONResponse(
            status_code=503,
            content={"error": "Model is not available. Check /health for details."},
        )

    results = _top3(text)
    return {
        "category":   results[0]["category"],
        "confidence": results[0]["confidence"],
        "top_3":      results,
    }


# ── Gradio interface ─────────────────────────────────────────────────────────

def predict(text: str) -> dict:
    """Gradio prediction function — returns a label-confidence dict."""
    if not text or not text.strip():
        return {"⚠ Please enter some text": 1.0}

    if not _model_loaded:
        return {"⚠ Model not loaded — run train.py first": 1.0}

    results = _top3(text.strip())
    return {r["category"]: r["confidence"] for r in results}


with gr.Blocks(title="Document Classifier") as demo:

    gr.Markdown(
        """
        # 📄 Document Classifier
        Paste any text below to classify it into one of **8 newsgroup categories**
        spanning science, computing, sports, and politics.
        The bar chart shows the top-3 predictions with confidence scores.
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="Paste your document here",
                placeholder="Type or paste your document text here…",
                lines=10,
            )
            with gr.Row():
                clear_btn  = gr.ClearButton(text_input, value="Clear")
                submit_btn = gr.Button("Classify", variant="primary")

        with gr.Column(scale=2):
            label_output = gr.Label(
                label="Predicted Category",
                num_top_classes=3,
            )

    gr.Examples(
        examples=[
            [
                "NASA scientists announced a breakthrough in understanding the Martian "
                "atmosphere, revealing unexpected levels of methane that could hint at "
                "subsurface geological or even biological activity."
            ],
            [
                "The patient presented with acute myocardial infarction. An emergency "
                "angioplasty was performed and a stent was placed in the left anterior "
                "descending artery. Post-procedure troponin levels were monitored closely."
            ],
            [
                "The home team scored a hat-trick in the third period to overturn a "
                "two-goal deficit and clinch the Stanley Cup series with a dramatic "
                "overtime winner from the left wing."
            ],
            [
                "Public key cryptography relies on the computational difficulty of "
                "factoring large integers. RSA encryption uses a pair of keys derived "
                "from two large prime numbers to secure data transmission."
            ],
            [
                "The senator's bill proposes sweeping changes to federal campaign finance "
                "law, capping individual donations and requiring full disclosure of "
                "political action committee funding sources."
            ],
        ],
        inputs=text_input,
        label="Try an example",
    )

    submit_btn.click(fn=predict, inputs=text_input, outputs=label_output)
    text_input.submit(fn=predict, inputs=text_input, outputs=label_output)

    gr.Markdown(
        """
        ---
        **Categories:** `comp.graphics` · `comp.sys.ibm.pc.hardware` · `rec.sport.hockey`
        · `sci.crypt` · `sci.electronics` · `sci.med` · `sci.space` · `talk.politics.misc`

        **API:** A REST endpoint is available at `/classify` (POST). See `/docs` for the
        full OpenAPI specification.
        """
    )


# Mount Gradio inside the FastAPI app — Gradio UI is served from "/"
app = gr.mount_gradio_app(app, demo, path="/")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=7860,
        log_level="info",
    )
