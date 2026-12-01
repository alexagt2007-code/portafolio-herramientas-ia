from pathlib import Path

import gradio as gr
from transformers import pipeline

clasificador = pipeline("image-classification", model="google/mobilenet_v2_1.0_224")


def clasificar(imagen):
    resultados = clasificador(imagen, top_k=3)
    return {r["label"]: r["score"] for r in resultados}


ejemplos = sorted(str(p) for p in Path("ejemplos").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

demo = gr.Interface(
    fn=clasificar,
    inputs=gr.Image(type="pil", label="Tu foto"),
    outputs=gr.Label(num_top_classes=3, label="Lo que ve el modelo"),
    title="¿Qué hay en la foto?",
    description="Clasifica tu imagen con el modelo google/mobilenet_v2_1.0_224.",
    examples=ejemplos,
)

demo.launch()
