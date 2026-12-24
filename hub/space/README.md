---
title: LeRealityNet
emoji: 📦
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
license: apache-2.0
short_description: A learned Kalman loop tracking real conveyor takes, in Rerun
models:
- Movendi/LeRealityNet
datasets:
- Movendi/conveyor-takes
---

# LeRealityNet on a real conveyor

Five real takes from [Movendi/conveyor-takes](https://huggingface.co/datasets/Movendi/conveyor-takes),
tracked by the models of [Movendi/LeRealityNet](https://huggingface.co/Movendi/LeRealityNet), in
Rerun's web viewer. Captured using Movendi iris-medium on a Movendi Reality Engine computer.

The page is built by `hub/space/build.py` in
[LeRealityNet](https://github.com/LeRealityNet/LeRealityNet): it runs `lrn/demo.py` on each take and
keeps the recordings. `hub/live/` is the same demo as an interactive Gradio app.
