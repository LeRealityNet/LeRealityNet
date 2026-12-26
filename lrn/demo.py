"""The demo behind the Hugging Face Space: one take, a few process models, a light Rerun recording.

    python -m lrn.demo PATH/TO/TAKE --save out/demo.rrd     # then: rerun out/demo.rrd
    python -m lrn.demo PATH/TO/TAKE --models "constant velocity" v3 v3-actions

Frame by frame (the "frame" timeline) it shows the take's points (the belt near the object, thinned
to one point per BELT_VOXEL cell every BELT_EVERY frames; the object in full), the measured object
(grey), and for each process model its belief, where the loop thinks the object is now, and its
open-loop forecast of the next 0.5 s, drawn as a path. The view follows the object. --clip keeps
only the window where the models' forecasts differ most (with --versus A B: where A beats B most).
The table scores each model as lrn.take does, with no ground truth: each forecast is compared with
the observation that arrives later.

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
BELT_VOXEL = 0.006                                         # m, one belt point per cell
BELT_EVERY = 2                                             # frames between belt updates (15 fps)
BELT_VIEW = 0.4                                            # m of belt drawn on either side of the object
FOLLOW_SMOOTH = 0.5                                        # s, the smoothing of the followed point
EYE = np.array([-0.17, -0.25, 0.19])                       # the viewer's eye from the object, model frame (m)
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


def errors(d: Demo) -> dict[str, np.ndarray]:
    """Per frame and model, the distance (mm) from the HORIZON-second forecast to the measured object
    HORIZON seconds later; nan where either is missing."""
    meas, n = d.meas, len(d.take)
    h = round(HORIZON * d.take.fps)
    later = np.full((n, 3), np.nan)
    ok = meas["seen"][h:]
    later[:n - h][ok] = meas["learned"][h:][ok]
    return {name: 1000 * np.linalg.norm(f[:, -1] - later, axis=1) for name, f in d.forecast.items()}


def clip(d: Demo, seconds: float = 6.0, settle: float = 1.0, versus: tuple[str, str] | None = None,
         avoid: range | None = None) -> range:
    """A `seconds`-long window of the take, by the models' `errors`.

    versus=None: where the forecasts differ most, the largest spread (worst minus best model).
    versus=(a, b): where model a beats model b most, the largest (b's error minus a's); swap them for
    where a loses most. The window has the largest median of that score (ties go to the larger mean)
    among windows where at least 60 % of frames have it. A frame counts only once every model has
    tracked for `settle` seconds, so a track's start-up does not pick the clip. Windows overlapping
    `avoid` are left out while there are others."""
    n, w = len(d.take), round(seconds * d.take.fps)
    if w >= n or len(d.forecast) < 2:
        return range(n)
    e = errors(d)
    if versus is None:
        x = np.stack(list(e.values()))
        score = x.max(0) - x.min(0)                     # nan where any model has no error
    else:
        score = e[versus[1]] - e[versus[0]]
    for b in getattr(d, "belief", {}).values():         # frames since each model's track started
        on = np.isfinite(b).all(1)
        age = np.zeros(n)
        for i in range(1, n):
            age[i] = age[i - 1] + 1 if on[i] and on[i - 1] else 0
        score[age < settle * d.take.fps] = np.nan
    starts = range(n - w + 1)
    if avoid is not None:
        apart = [s for s in starts if s + w <= avoid.start or s >= avoid.stop]
        starts = apart or starts
    best, a = None, starts[0]
    for s in starts:
        x = score[s:s + w]
        x = x[np.isfinite(x)]
        if len(x) < 0.6 * w:
            continue
        v = (float(np.median(x)), float(x.mean()))
        if best is None or v > best:
            best, a = v, s
    return range(a, a + w)


def clip_table(d: Demo, frames: range) -> str:
    """The 0.5 s forecast error in a clip, as a markdown table."""
    L = ["| model | forecast 0.5 s in the clip (median, mm) | 90th percentile (mm) |", "|---|---|---|"]
    for name, e in errors(d).items():
        x = e[frames.start:frames.stop]
        x = x[np.isfinite(x)]
        p50, p90 = (np.percentile(x, [50, 90]) if len(x) else (np.nan, np.nan))
        L.append(f"| {name} | {p50:.1f} | {p90:.1f} |")
    return "\n".join(L)


def focus(d: Demo) -> np.ndarray:
    """Per frame, the point the view follows (model frame): the measured object's x along the belt,
    filled across gaps and smoothed over FOLLOW_SMOOTH seconds, on the belt's centre line."""
    meas, n = d.meas, len(d.take)
    seen = np.flatnonzero(meas["seen"])
    x = np.interp(np.arange(n), seen, meas["learned"][seen, 0]) if len(seen) else np.zeros(n)
    k = max(1, round(FOLLOW_SMOOTH * d.take.fps)) | 1
    x = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    z = float(np.median(meas["learned"][seen, 2])) if len(seen) else 0.0
    return np.stack([x, np.zeros(n), np.full(n, z)], 1)


def log(d: Demo, rec, every: int = 30, frames: range | None = None) -> Iterator[int]:
    """Log the demo into a Rerun RecordingStream, for `frames` (default: the whole take); yields the
    frame reached every `every` frames, so a caller can stream the recording while it is written.

    The view follows the object: the entities are logged in the take's frame under "world", and
    "world" is shifted each frame so that `focus` stays at the view's centre."""
    import rerun as rr
    import rerun.blueprint as rrb
    take, meas = d.take, d.meas
    frames = range(len(take)) if frames is None else frames
    eye = take.from_model(EYE) - take.from_model(np.zeros(3))              # model -> take frame
    rec.send_blueprint(rrb.Blueprint(
        rrb.Spatial3DView(origin="/", contents="/**", name=take.path.name,
                          eye_controls=rrb.EyeControls3D(position=eye, look_target=(0.0, 0.0, 0.0),
                                                         eye_up=(0.0, 0.0, 1.0))),
        rrb.TimePanel(state="expanded", timeline="frame"), collapse_panels=True))
    rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    f_model = focus(d)
    centre = np.stack([take.from_model(p) for p in f_model])
    for i in frames:
        rec.set_time("frame", sequence=i)
        fr = take.frame(i)
        rec.log("world", rr.Transform3D(translation=-centre[i]))
        if (i - frames.start) % BELT_EVERY == 0:
            rec.log("world/belt", belt_points(take, fr, f_model[i, 0]))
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
            else:
                rec.log(f"world/{entity(name)}/belief", rr.Clear(recursive=False))
            p = d.forecast[name][i]
            if np.isfinite(p).all():
                rec.log(f"world/{entity(name)}/forecast",
                        rr.LineStrips3D([take.from_model(p)], colors=[c], radii=0.002))
            else:
                rec.log(f"world/{entity(name)}/forecast", rr.Clear(recursive=False))
        if (i - frames.start + 1) % every == 0 or i == frames.stop - 1:
            yield i


def belt_points(take: Take, fr, x: float | None = None):
    """The frame's points in the belt box, without the object, within BELT_VIEW of x along the belt
    (model frame; all of them if x is None), thinned to one real point per BELT_VOXEL cell."""
    import rerun as rr
    keep = take.in_box(fr.xyz)
    if fr.label is not None:
        keep &= ~np.isin(fr.label, OBJECT_LABELS)
    if x is not None:
        keep &= np.abs(take.to_model(fr.xyz)[:, 0] - x) < BELT_VIEW
    idx = np.flatnonzero(keep)
    _, first = np.unique(np.floor(fr.xyz[idx] / BELT_VOXEL).astype(np.int64), axis=0, return_index=True)
    idx = idx[np.sort(first)]
    return rr.Points3D(fr.xyz[idx], colors=fr.rgb[idx] if fr.rgb is not None else None,
                       radii=BELT_VOXEL / 3)


def entity(name: str) -> str:
    """A model's name as a Rerun entity path part (no spaces)."""
    return name.replace(" ", "_")


def save(d: Demo, path: str | Path, frames: range | None = None) -> Path:
    import rerun as rr
    rec = rr.RecordingStream("lerealitynet_demo")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rec.save(str(path))
    for _ in log(d, rec, frames=frames):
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
    ap.add_argument("--clip", type=float, default=0.0,
                    help="record only the window of this many seconds where the models differ most")
    ap.add_argument("--versus", nargs=2, metavar=("A", "B"),
                    help="with --clip: the window where model A beats model B most")
    a = ap.parse_args()
    d = run(a.take, a.models, a.checkpoints, a.mode)
    print(f"{d.take.path.name}: {len(d.take)} frames, object seen in {int(d.meas['seen'].sum())}")
    print(table(d))
    frames = clip(d, a.clip, versus=tuple(a.versus) if a.versus else None) if a.clip else None
    if frames is not None:
        print(f"\nclip: frames {frames.start}-{frames.stop - 1}\n{clip_table(d, frames)}")
    if a.save:
        print(f"-> {save(d, a.save, frames)}  (open with: rerun {a.save})")


if __name__ == "__main__":
    main()
