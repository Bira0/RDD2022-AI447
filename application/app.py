
import spaces
import os
import gradio as gr
import supervision as sv
import numpy as np
import hashlib
from pathlib import Path

from collections import Counter
from huggingface_hub import hf_hub_download
from rfdetr import RFDETRSmall
from ultralytics import YOLO

#Model loading

repo_id = "bira0/RDD22_RFDETR_Checkpoints"
token = os.environ["HF_TOKEN"]

rf_path = "multiscale_Exp_RFDETR/progressive/stage8_1024/checkpoint_best_total.pth"
yolo_path = "yahya/Experiments/Experiment_2_SY_Final/best.pt"

rf_model = RFDETRSmall.from_checkpoint(
    hf_hub_download(repo_id, rf_path, token=token),
    device="cuda"
)

yolo_model = YOLO(
    hf_hub_download(repo_id, yolo_path, token=token)
).to("cuda")

#Prediction and visualization

models = ["RF-DETR Small", "YOLO26n"]

classes = {
    "D00": ("Longitudinal cracks", "#49C8FF"),
    "D10": ("Transverse cracks", "#FFD153"),
    "D20": ("Alligator cracks", "#BE9BFF"),
    "D40": ("Potholes", "#FF687E")
}

palette = sv.ColorPalette.from_hex(
    [color for _, color in classes.values()]
)

box = sv.BoxAnnotator(color=palette, thickness=3)
label = sv.LabelAnnotator(color=palette, text_color=sv.Color.BLACK)


# GPU inference
@spaces.GPU(duration=30)
def infer(image, selected):

    predictions = {}

    for model in selected:
        if model == models[0]:
            pred = rf_model.predict(image, threshold=0.1)
        else:
            result = yolo_model.predict(
                image, conf=0.1, imgsz=640,
                device=0, verbose=False
            )[0]
            pred = sv.Detections.from_ultralytics(result)

        predictions[model] = (
            pred.xyxy,
            pred.confidence,
            pred.data.get("class_name", [])
        )

    return predictions


# Filter and visualize cached predictions
def predict(image, threshold, model, cached):

    boxes, scores, codes = cached

    if len(boxes) == 0:
        return np.array(image), Counter(), []

    keep = scores >= threshold

    boxes = boxes[keep]
    scores = scores[keep]
    codes = np.array(codes)[keep]

    if len(boxes) == 0:
        return np.array(image), Counter(), []

    pred = sv.Detections(
        xyxy=boxes,
        confidence=scores,
        class_id=np.array([
            list(classes).index(c) for c in codes
        ])
    )

    scene = np.array(image)[:, :, ::-1].copy()
    scene = box.annotate(scene, pred)

    scene = label.annotate(
        scene, pred,
        labels=[
            f"{c} {classes[c][0]} {s:.0%}"
            for c, s in zip(codes, scores)
        ]
    )

    details = [
        [model, c, classes[c][0], round(float(s) * 100, 1)]
        for c, s in zip(codes, scores)
    ]

    return scene[:, :, ::-1].copy(), Counter(codes), details


# Detection function
def detect(image, threshold, selection, cache):

    if image is None:
        return None, None, [], [], "Upload a road image.", {}

    image = image.convert("RGB")

    key = (
        image.size,
        hashlib.sha256(image.tobytes()).hexdigest()
    )

    if cache.get("key") != key:
        cache = {"key": key, "predictions": {}}

    selected = models if selection == "Compare both" else [selection]

    missing = [
        m for m in selected
        if m not in cache["predictions"]
    ]

    if missing:
        print("Requesting GPU for:", missing, flush=True)
        cache["predictions"].update(infer(image, missing))

    counts, details, views = {}, [], []

    for model in selected:
        result, count, rows = predict(
            image, threshold, model,
            cache["predictions"][model]
        )

        counts[model] = count
        details.extend(rows)
        views.append(gr.update(value=result, label=model))

    if len(selected) == 1:
        views.insert(0, gr.update(
            value=image, label="Original image"
        ))

    summary = [
        [f"{code} {name}"] +
        [counts[m][code] if m in counts else "N/A" for m in models]
        for code, (name, _) in classes.items()
    ]

    summary.insert(0, ["Total detections"] + [
        sum(counts[m].values()) if m in counts else "N/A"
        for m in models
    ])

    status = "Detection complete" if details else "No target damage detected"

    return views[0], views[1], summary, details, status, cache

#Theme and styling

theme = gr.themes.Base(
    primary_hue="blue",
    neutral_hue="slate"
).set(
    body_background_fill_dark="#080D19",
    block_background_fill_dark="#101A2E",
    block_border_color_dark="#263853",
    input_background_fill_dark="#0B1426",
    body_text_color_dark="#EEF4FF"
)

css = """
.gradio-container {max-width: 100% !important; padding: 20px !important;}
#header {border-bottom: 2px solid #408BFF; padding-bottom: 12px;}
#header h1 {font-size: 27px; letter-spacing: -0.7px;}
#sidebar {background: #101A2E; padding: 16px; border: 1px solid #263853;}
#viewers {gap: 6px;}
#viewers .block {border: 1px solid #345384; border-radius: 4px;}
#viewers img {object-fit: contain;}
#status {color: #65AEFF; font-weight: 600;}
footer {display: none !important;}
"""


#Application interface

with gr.Blocks(
    title="Road Damage Detection",
    fill_width=True,
    analytics_enabled=False
) as app:

    gr.Markdown(
        "# Road Damage Detection\nAI447 / Computer Vision",
        elem_id="header"
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=230, elem_id="sidebar"):

            image = gr.Image(
                label="Source image", type="pil",
                sources=["upload"], height=180
            )
            
            gr.Examples(
                examples=[
                    [str(p)] for p in sorted(Path("samples").glob("*"))
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                ],
                inputs=[image],
                label="Sample road images",
                cache_examples=False,
                examples_per_page=4
            )            

            selection = gr.Radio(
                ["Compare both"] + models,
                value="Compare both",
                label="Detection model"
            )

            threshold = gr.Slider(
                0.1, 0.9, value=0.5,
                step=0.05, label="Confidence threshold"
            )

            gr.Markdown("### Damage classes")

            gr.HTML("".join(
                f'<p style="color:{color}"><b>{code}</b> {name}</p>'
                for code, (name, color) in classes.items()
            ))

        with gr.Column(scale=4):

            status = gr.Markdown(
                "Upload a road image.", elem_id="status"
            )

            with gr.Row(elem_id="viewers"):

                left = gr.Image(
                    label=models[0], height=420,
                    interactive=False,
                    buttons=["fullscreen", "download"]
                )

                right = gr.Image(
                    label=models[1], height=420,
                    interactive=False,
                    buttons=["fullscreen", "download"]
                )

            with gr.Row():

                summary = gr.Dataframe(
                    headers=["Damage class"] + models,
                    label="Detection summary",
                    datatype="str",
                    interactive=False
                )

                details = gr.Dataframe(
                    headers=["Model", "Class", "Damage type", "Confidence (%)"],
                    label="Detection details",
                    interactive=False, max_height=260
                )

    cache = gr.State({})

    gr.on(
        triggers=[image.change, threshold.change, selection.change],
        fn=detect,
        inputs=[image, threshold, selection, cache],
        outputs=[left, right, summary, details, status, cache],
        trigger_mode="always_last",
        concurrency_limit=1
    )

app.launch(
    theme=theme,
    css=css,
    footer_links=[],
    run_history=False
)
