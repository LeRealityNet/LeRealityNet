---
license: apache-2.0
library_name: pytorch
pipeline_tag: other
tags:
- physical-ai
- reality-model
- world-model
- kalman-filter
- tracking
- forecasting
- robotics
datasets:
- Movendi/conveyor-takes
---

# LeRealityNet models

The trained models of [LeRealityNet](https://github.com/LeRealityNet/LeRealityNet), a small, open
testbed for reality models. A reality model keeps a persistent estimate of the physical world and
runs one loop every frame: predict where things should be, observe, compare, correct.

In LeRealityNet the loop is a Kalman filter whose process model is learned. Per object and per
step, the network outputs the mean acceleration and its uncertainty, which are the filter's control
input and process noise. Each object carries a memory of 64 numbers, updated by a recurrent cell from
what the loop just learned about it. The network is trained inside the loop, through occlusions.

Every model here was trained **in simulation only**, on a laptop CPU, from fixed seeds. Training is
deterministic: the repository's command rebuilds a checkpoint bit for bit.

Try it in the browser: [the LeRealityNet Space](https://huggingface.co/spaces/Movendi/LeRealityNet)
runs these models on real conveyor takes and shows them in the Rerun viewer.

## Models

| folder | model | world | training | parameters |
|---|---|---|---|---|
| `v3-actions/` | **the current release**: v3, also reading the actions it is told about (a commanded push) | v1 | 20k steps, 3 seeds | 46.4 k |
| `v3/` | the model of the real-data results: LatentNet, told each body's shape and the guide rails; `v3_shape_blind_s0` is the ablation not told the shape | v1 | 20k steps, 3 seeds | 45.4 k |
| `v2.1/` | LatentNet; `learned_g_s0` is the ceiling, told the gravity | v0 | 20k steps, 3 seeds | 43.8 k |
| `v2/` | LatentNet, and the gravity-given ceiling | v0 | 10k steps, 3 seeds | 43.8 k |
| `v2-actions/` | LatentNet that reads commanded pushes | v0 | 10k steps, 3 seeds | 44.8 k |
| `v1.1/` | DynamicsNet: a window MLP with a residual on a parabola through the last 32 frames | v0 | 10k steps, 3 seeds | 35.5 k |
| `v1/` | DynamicsNet without the residual | v0 | 10k steps, 3 seeds | 32.4 k |
| `cloud/` | point-cloud models on simulated stereo views: `pointobs.pt` (PointObsNet), `objectnet.pt` (ObjectNet), `attend.pt` (attention attribution) | v0, v1 | see the repository | 43.1 k, 43.5 k, 5.3 k |

Each process model's `.json` holds its settings, training time and validation curve. World v0 is
boxes that fall, bounce and ride a belt, each with its own hidden gravity, belt speed, restitution
and friction; world v1 adds rolling spheres and guide rails.

## Results

On held-out simulated trajectories (world v1, median error at 0.5 s), v3-actions is at 4.6 mm, against
20.2 mm for constant velocity and 14.0 mm for a ballistic model given the true gravity. It holds
across regimes: landings about 15 times better than the best baseline, bounces about 3 times.
[Full tables](https://github.com/LeRealityNet/LeRealityNet#results-v3-actions-3-seeds-held-out-test-sets).

On real conveyor takes, v3 transfers from simulation, but not everywhere: on clean single-object
tracks from other days it ties constant velocity, and its real error sits in the few moments with an
abrupt change, contacts above all. The takes are the
[Movendi/conveyor-takes](https://huggingface.co/datasets/Movendi/conveyor-takes) dataset, captured
using Movendi iris-medium on a Movendi Reality Engine computer.

## Use

```bash
pip install "lerealitynet[viz] @ git+https://github.com/LeRealityNet/LeRealityNet"
hf download Movendi/LeRealityNet --local-dir lrn-checkpoints
```

```python
import torch
from lrn.model import load

net = load("lrn-checkpoints/v3-actions/v3_actions_s0.pt", torch.device("cpu"))
```

The files are PyTorch checkpoints holding tensors and plain data only; `lrn.model.load` reads them
with `weights_only=True`. To run a model on a recorded take and view it in Rerun:

```bash
python -m lrn.demo PATH/TO/TAKE --checkpoints lrn-checkpoints --models v3 v3-actions --save demo.rrd
rerun demo.rrd
```

## Limits

The filter's structure, the measurement model and the association are hand-specified; only the
dynamics and the per-object memory are learned. Bodies do not collide with each other. The model
runs at 60 Hz. See [Limits](https://github.com/LeRealityNet/LeRealityNet#limits).

## Citation

```bibtex
@misc{leroy2026lerealitynet,
  author = {Leroy, Luc H.},
  title  = {LeRealityNet: a minimal, reproducible testbed for reality models},
  year   = {2026},
  url    = {https://github.com/LeRealityNet/LeRealityNet}
}
```

Apache License 2.0. Funded by Movendi.
