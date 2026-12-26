"""Build the static Hugging Face Space: LeRealityNet on five real conveyor takes, in Rerun's web viewer.

The loop (lrn.demo) runs here, once per take, with every model. The page holds the recordings, their
scores and Rerun's web viewer; it needs no server, so it is a free static Space.

    python hub/space/build.py OUT                          # takes and models from the Hub
    LRN_CHECKPOINTS=checkpoints LRN_TAKES=PATH/TO/TAKES python hub/space/build.py OUT
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from lrn import demo

DATASET = "Movendi/conveyor-takes"
MODEL_REPO = "Movendi/LeRealityNet"
CAPTURE = "Captured using Movendi iris-medium on a Movendi Reality Engine computer."
# Rerun's web viewer, the rerun-sdk version. Its Wasm is too large for the CDNs, so the page ships it.
VIEWER = "https://registry.npmjs.org/@rerun-io/web-viewer/-/web-viewer-0.47.0.tgz"
VIEWER_SHA512 = "t9Ym9kywB21qYlD1pF63veFR96uuyL+sWieFLzVYeGVtXA8HfGi1rocIoYNBack/2M/QrsoQWjo39/PWTL7lgw=="
TAKES = {   # label -> (subset, take); the first two are on the benchmark's test day
    "Egg, moving belt (23 Sep, test day)": ("sep16-23", "rec-20260923-213509"),
    "Ball, moving belt (23 Sep, test day)": ("sep16-23", "rec-20260923-164549"),
    "Ball, moving belt (16 Sep)": ("sep16-23", "rec-20260916-184301"),
    "Egg, moving belt (17 Sep)": ("sep16-23", "rec-20260917-000208"),
    "Ball rolled by hand, belt stopped (23 Sep)": ("sep16-23", "rec-20260923-001108"),
}
CLIP = 4.0                  # s per clip
MODEL, BASELINE = "v3-actions", "constant velocity"
CLIPS = {   # per take, the window where MODEL does best, then worst, against BASELINE
    "best": (f"Best for {MODEL} against {BASELINE}", (MODEL, BASELINE)),
    "worst": (f"Worst for {MODEL} against {BASELINE}", (BASELINE, MODEL)),
}
HERE = Path(__file__).resolve().parent


def checkpoints() -> Path:
    if os.environ.get("LRN_CHECKPOINTS"):
        return Path(os.environ["LRN_CHECKPOINTS"])
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODEL_REPO, allow_patterns=["v3/*", "v3-actions/*", "cloud/*"]))


def take_dir(subset: str, take: str, work: Path) -> Path:
    if os.environ.get("LRN_TAKES"):
        return Path(os.environ["LRN_TAKES"]) / take
    from huggingface_hub import hf_hub_download
    tar = hf_hub_download(DATASET, f"{subset}/{take}.tar", repo_type="dataset")
    with tarfile.open(tar) as tf:
        tf.extractall(work, filter="data")
    return work / take


def viewer(out: Path) -> None:
    """Rerun's web viewer (index.js, re_viewer.js, re_viewer_bg.wasm) from its npm package, checked."""
    data = urllib.request.urlopen(VIEWER, timeout=120).read()
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != VIEWER_SHA512:
        raise SystemExit(f"{VIEWER}: checksum mismatch")
    (out / "viewer").mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        for name in ("index.js", "re_viewer.js", "re_viewer_bg.wasm"):
            (out / "viewer" / name).write_bytes(tf.extractfile(f"package/{name}").read())


def table_html(markdown: str) -> str:
    """A markdown table (demo.table, demo.clip_table) as an HTML table."""
    rows = [r.strip("|").split("|") for r in markdown.splitlines()]
    head = "".join(f"<th>{html.escape(c.strip())}</th>" for c in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c.strip())}</td>" for c in r) + "</tr>"
                   for r in rows[2:])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build(out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "recordings").mkdir(exist_ok=True)
    ckpt, takes = checkpoints(), []
    with tempfile.TemporaryDirectory() as work:
        for label, (subset, name) in TAKES.items():
            d = demo.run(take_dir(subset, name, Path(work)), tuple(demo.MODELS), ckpt)
            clips, first = [], None
            for key, (title, versus) in CLIPS.items():
                frames = demo.clip(d, CLIP, versus=versus, avoid=first)
                first = first or frames
                rrd = demo.save(d, out / "recordings" / f"{name}-{key}.rrd", frames)
                tag = hashlib.sha256(rrd.read_bytes()).hexdigest()[:12]      # a new URL when it changes
                clips.append({"label": title, "rrd": f"recordings/{name}-{key}.rrd?v={tag}",
                              "frames": f"frames {frames.start} to {frames.stop - 1}",
                              "table": table_html(demo.clip_table(d, frames))})
                print(f"{name}, {key}: {frames.start}-{frames.stop - 1}\n{demo.clip_table(d, frames)}")
            takes.append({"label": label, "take": name, "clips": clips, "table": table_html(demo.table(d)),
                          "about": f"{name}: {len(d.take)} frames at {d.take.fps:.0f} fps, the object "
                                   f"seen in {int(d.meas['seen'].sum())}."})
    page = (HERE / "index.html").read_text()
    viewer(out)
    page = page.replace("__TAKES__", json.dumps(takes)).replace("__SECONDS__", f"{CLIP:.0f}")
    page = page.replace("__CAPTURE__", CAPTURE).replace("__DATASET__", DATASET)
    page = page.replace("__MODEL_REPO__", MODEL_REPO)
    (out / "index.html").write_text(page)
    shutil.copy(HERE / "README.md", out / "README.md")
    return takes


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    build(ap.parse_args().out)
