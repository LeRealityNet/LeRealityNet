"""LeRealityNet on real conveyor takes, in the Rerun viewer: the interactive Gradio app.

The published Space is the static page of hub/space/; this app needs a Gradio host (a paid
organisation plan, a personal Space, or a local run).

Pick a take and the process models; the Space downloads the take from the dataset and the
checkpoints from the model repository, runs the loop (lrn.demo) and streams the recording.

Local run, with the repository's checkpoints and a folder of extracted takes:
    LRN_CHECKPOINTS=checkpoints LRN_TAKES=PATH/TO/TAKES python hub/live/app.py
"""
from __future__ import annotations

import functools
import os
import tarfile
import uuid
from pathlib import Path

import gradio as gr
import rerun as rr
from gradio_rerun import Rerun
from huggingface_hub import hf_hub_download, snapshot_download

from lrn import demo

DATASET = "Movendi/conveyor-takes"
MODEL_REPO = "Movendi/LeRealityNet"
CAPTURE = "Captured using Movendi iris-medium on a Movendi Reality Engine computer."
TAKES = {   # label -> (subset, take); the first two are on the benchmark's test day
    "Ball, moving belt (23 Sep, test day)": ("sep16-23", "rec-20260923-164549"),
    "Egg, moving belt (23 Sep, test day)": ("sep16-23", "rec-20260923-213509"),
    "Ball, moving belt (16 Sep)": ("sep16-23", "rec-20260916-184301"),
    "Egg, moving belt (17 Sep)": ("sep16-23", "rec-20260917-000208"),
    "Ball rolled by hand, belt stopped (23 Sep)": ("sep16-23", "rec-20260923-001108"),
}
WORK = Path(os.environ.get("LRN_WORK", "/tmp/lrn"))


@functools.cache
def checkpoints() -> Path:
    local = os.environ.get("LRN_CHECKPOINTS")
    if local:
        return Path(local)
    return Path(snapshot_download(MODEL_REPO, allow_patterns=["v3/*", "v3-actions/*", "cloud/*"]))


def take_dir(subset: str, take: str) -> Path:
    local = os.environ.get("LRN_TAKES")
    if local:
        return Path(local) / take
    out = WORK / "takes"
    if not (out / take / "index.json").exists():
        tar = hf_hub_download(DATASET, f"{subset}/{take}.tar", repo_type="dataset")
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as tf:
            tf.extractall(out, filter="data")
    return out / take


@functools.lru_cache(maxsize=16)
def run(label: str, models: tuple[str, ...]) -> demo.Demo:
    return demo.run(take_dir(*TAKES[label]), models, checkpoints())


def show(label: str, models: list[str]):
    models = tuple(m for m in demo.MODELS if m in models) or ("v3",)
    yield None, f"Running the loop on {TAKES[label][1]} (about a minute the first time)..."
    d = run(label, models)
    rec = rr.RecordingStream("lerealitynet_demo", recording_id=str(uuid.uuid4()))
    stream = rec.binary_stream()
    text = (f"**{d.take.path.name}**: {len(d.take)} frames at {d.take.fps:.0f} fps, the object seen in "
            f"{int(d.meas['seen'].sum())}. Forecast errors are measured against the observations that "
            f"arrive later (there is no ground truth).\n\n{demo.table(d)}")
    for _ in demo.log(d, rec, every=60):
        yield stream.read(), text
    rec.flush()
    yield stream.read(), text


INTRO = f"""# LeRealityNet on a real conveyor

[LeRealityNet](https://github.com/LeRealityNet/LeRealityNet) is a small, open testbed for reality
models: a Kalman loop whose process model is learned. Here its models, trained in simulation only,
track a ball or an egg on a real conveyor and forecast where it will be.

In the viewer, press play or scrub the **frame** timeline: the grey box is the measured object, each
coloured box is a model's belief, and each line its forecast of the next 0.5 s (orange: constant
velocity, blue: v3, green: v3-actions, the current release).

Takes: [{DATASET}](https://huggingface.co/datasets/{DATASET}). {CAPTURE}
Models: [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}).
"""

with gr.Blocks(title="LeRealityNet") as app:
    gr.Markdown(INTRO)
    with gr.Row():
        take = gr.Dropdown(list(TAKES), value=next(iter(TAKES)), label="Take")
        models = gr.CheckboxGroup(list(demo.MODELS), value=list(demo.MODELS), label="Process models")
        go = gr.Button("Run", variant="primary")
    viewer = Rerun(streaming=True, height=620, panel_states={"time": "expanded", "blueprint": "hidden",
                                                             "selection": "hidden"})
    scores = gr.Markdown()
    go.click(show, [take, models], [viewer, scores])

if __name__ == "__main__":
    app.launch()
