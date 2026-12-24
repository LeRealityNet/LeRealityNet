"""The demo behind the Hugging Face Space: one take, a few process models, a light Rerun recording.

    python -m lrn.demo PATH/TO/TAKE --save out/demo.rrd     # then: rerun out/demo.rrd
    python -m lrn.demo PATH/TO/TAKE --models "constant velocity" v3 v3-actions

Frame by frame (the "frame" timeline) it shows the take's points (the belt thinned to one point per
BELT_VOXEL cell, every BELT_EVERY frames, so it moves but stays light; the object in full), the
measured object (grey), and for each process model its belief, where the loop thinks the object is
now, and its open-loop forecast of the next 0.5 s, drawn as a path. The table scores each model as
lrn.take does, with no ground truth: each forecast is compared with the observation that arrives
later.

Checkpoints are passed as a directory laid out like the repository's checkpoints/ (or the Hugging
Face model repository), so the demo runs from an installed package. Requires the "viz" extra for
the recording.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .loop import Tracker
from .predict import SIGMA_OBS, ConstantVelocity
from .sim import FPS
from .take import OBJECT_LABELS, Take, _clone, measure, scene_vector, track

CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints"
MODELS = {"constant velocity": None,                      # name -> checkpoint, relative to the directory
          "v3": "v3/v3_s0.pt",                             # the model of the real-data results
          "v3-actions": "v3-actions/v3_actions_s0.pt"}     # the current release
DEFAULT = ("constant velocity", "v3")
KW = {"constant velocity": {"q_scale": 1.0, "sigma_a": 10.0}}   # the loop settings of lrn.take.evaluate
KW_LEARNED = {"q_scale": 2.0, "sigma_a": 1.0}
COLOURS = {"constant velocity": (235, 140, 40), "v3": (42, 120, 214), "v3-actions": (60, 185, 110)}
HORIZON = 0.5                                              # s, the forecast drawn
BELT_VOXEL = 0.01                                          # m, one belt point per cell
BELT_EVERY = 2                                             # frames between belt updates (15 fps)
EYE = np.array([0.15, -0.65, 0.55])                        # the viewer's eye, from the belt's centre (m)
MEASURED = (70, 70, 70)


@dataclass
class Demo:
    take: Take
    meas: dict
    shape: np.ndarray                     # the object's half extent (m)
    belief: dict[str, np.ndarray]         # model -> (frames, 3), model frame, nan before tracking
    forecast: dict[str, np.ndarray]       # model -> (frames, steps, 3), the open-loop path from each frame
    scores: list[dict]                    # one row per model


CPU = torch.device("cpu")


def load_models(names, checkpoints: Path) -> dict:
    from .model import load
    out = {}
    for n in names:
        if n not in MODELS:
            raise SystemExit(f"unknown model {n!r}; choose from {', '.join(MODELS)}")
        out[n] = ConstantVelocity() if MODELS[n] is None else load(checkpoints / MODELS[n], CPU)
    return out


def run(take_dir: str | Path, names=DEFAULT, checkpoints: str | Path = CHECKPOINTS, mode: str = "labels",
        x_end: float = 0.75) -> Demo:
    """Measure the take with PointObsNet, run the loop with each model, keep every frame's belief and
    HORIZON-second forecast."""
    from .pointenc import PointObsNet
    checkpoints = Path(checkpoints)
    torch.set_grad_enabled(False)
    try:
        take = Take(take_dir)
        obs = PointObsNet()
        obs.load_state_dict(torch.load(checkpoints / "cloud" / "pointobs.pt", map_location="cpu",
                                       weights_only=True)["state"])
        meas = measure(take, mode, obs.eval())
        seen = meas["seen"]
        if seen.sum() < 2:
            raise SystemExit(f"{take.path.name}: no moving object found")
        ext = np.median(meas["extent"][seen], 0)
        scene = scene_vector(ext, x_end, rail_w=take.belt_half if take.rails else 0.0, rail_h=take.rail_h)
        z, R = meas["learned"], np.maximum(meas["var"], SIGMA_OBS ** 2)
        sub = max(1, round(FPS / take.fps))
        steps = round(HORIZON * FPS)                          # model steps of 1/60 s
        belief, forecast, scores = {}, {}, []
        for name, pred in load_models(names, checkpoints).items():
            path = np.full((len(take), steps, 3), np.nan, np.float32)

            def draw(f: int, trk: Tracker, path=path) -> None:
                c = _clone(trk)
                for k in range(steps):
                    c.predict()
                    c.correct(c.p, torch.tensor([False]))
                    path[f, k] = c.p[0].numpy()

            r = track(z, R, seen, pred, KW.get(name, KW_LEARNED), scene, sub, on_frame=draw)
            belief[name], forecast[name] = r["estimate"], path
            scores.append({"model": name, "frames": r["frames_tracked"], "nis_p50": r["nis_p50"],
                           **{k: r[k] for k in r if k.endswith("_mm")}})
        return Demo(take, meas, ext, belief, forecast, scores)
    finally:
        torch.set_grad_enabled(True)


def table(d: Demo) -> str:
    """The scores as a markdown table."""
    L = ["| model | forecast 0.25 s (median, mm) | forecast 0.5 s (median, mm) "
         "| 0.5 s, 90th percentile (mm) |", "|---|---|---|---|"]
    for s in d.scores:
        L.append(f"| {s['model']} | {s.get('forecast_0.25s_p50_mm', float('nan')):.1f} | "
                 f"{s.get('forecast_0.5s_p50_mm', float('nan')):.1f} | "
                 f"{s.get('forecast_0.5s_p90_mm', float('nan')):.1f} |")
    return "\n".join(L)


def log(d: Demo, rec, every: int = 30) -> Iterator[int]:
    """Log the demo into a Rerun RecordingStream; yields the frame reached every `every` frames, so a
    caller can stream the recording while it is written."""
    import rerun as rr
    import rerun.blueprint as rrb
    take, meas = d.take, d.meas
    target = take.box[0][:3, 3] if take.box is not None else np.zeros(3)      # the belt's centre
    rec.send_blueprint(rrb.Blueprint(
        rrb.Spatial3DView(origin="world", name=take.path.name, eye_controls=rrb.EyeControls3D(
            position=target + EYE, look_target=target, eye_up=(0.0, 0.0, 1.0))),
        rrb.TimePanel(state="expanded", timeline="frame"), collapse_panels=True))
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for i in range(len(take)):
        rec.set_time("frame", sequence=i)
        fr = take.frame(i)
        if i % BELT_EVERY == 0:
            rec.log("world/belt", belt_points(take, fr))
        if fr.label is not None:
            obj = np.isin(fr.label, OBJECT_LABELS)
            rec.log("world/object_points", rr.Points3D(fr.xyz[obj], radii=0.0015,
                                                       colors=fr.rgb[obj] if fr.rgb is not None else None))
        if meas["seen"][i]:
            rec.log("world/measured", rr.Boxes3D(centers=[take.from_model(meas["learned"][i])],
                                                 half_sizes=[d.shape], colors=[MEASURED]))
        else:
            rec.log("world/measured", rr.Clear(recursive=False))
        for name, b in d.belief.items():
            c = COLOURS.get(name, (200, 200, 200))
            if np.isfinite(b[i]).all():
                rec.log(f"world/{entity(name)}/belief",
                        rr.Boxes3D(centers=[take.from_model(b[i])], half_sizes=[d.shape], colors=[c]))
            p = d.forecast[name][i]
            if np.isfinite(p).all():
                rec.log(f"world/{entity(name)}/forecast",
                        rr.LineStrips3D([take.from_model(p)], colors=[c], radii=0.002))
            else:
                rec.log(f"world/{entity(name)}/forecast", rr.Clear(recursive=False))
        if (i + 1) % every == 0 or i == len(take) - 1:
            yield i


def belt_points(take: Take, fr):
    """The frame's points in the belt box, without the object, thinned to one real point per
    BELT_VOXEL cell."""
    import rerun as rr
    keep = take.in_box(fr.xyz)
    if fr.label is not None:
        keep &= ~np.isin(fr.label, OBJECT_LABELS)
    idx = np.flatnonzero(keep)
    _, first = np.unique(np.floor(fr.xyz[idx] / BELT_VOXEL).astype(np.int64), axis=0, return_index=True)
    idx = idx[np.sort(first)]
    return rr.Points3D(fr.xyz[idx], colors=fr.rgb[idx] if fr.rgb is not None else None, radii=0.004)


def entity(name: str) -> str:
    """A model's name as a Rerun entity path part (no spaces)."""
    return name.replace(" ", "_")


def save(d: Demo, path: str | Path) -> Path:
    import rerun as rr
    rec = rr.RecordingStream("lerealitynet_demo")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rec.save(str(path))
    for _ in log(d, rec):
        pass
    rec.flush()
    return Path(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT), help=f"from: {', '.join(MODELS)}")
    ap.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    ap.add_argument("--mode", choices=("labels", "motion"), default="labels")
    ap.add_argument("--save", help="write a Rerun recording here")
    a = ap.parse_args()
    d = run(a.take, a.models, a.checkpoints, a.mode)
    print(f"{d.take.path.name}: {len(d.take)} frames, object seen in {int(d.meas['seen'].sum())}")
    print(table(d))
    if a.save:
        print(f"-> {save(d, a.save)}  (open with: rerun {a.save})")


if __name__ == "__main__":
    main()
