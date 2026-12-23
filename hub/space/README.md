---
title: LeRealityNet
emoji: 📦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
license: apache-2.0
short_description: A learned Kalman loop tracking real conveyor takes, in Rerun
models:
- Movendi/LeRealityNet
datasets:
- Movendi/conveyor-takes
---

# LeRealityNet on a real conveyor

Pick a take and the process models: the Space downloads the take from
[Movendi/conveyor-takes](https://huggingface.co/datasets/Movendi/conveyor-takes) and the checkpoints
from [Movendi/LeRealityNet](https://huggingface.co/Movendi/LeRealityNet), runs the loop and shows it
in the Rerun viewer. The takes were captured using Movendi iris-medium on a Movendi Reality Engine
computer.

The code is `hub/space/` and `lrn/demo.py` in
[LeRealityNet](https://github.com/LeRealityNet/LeRealityNet).
