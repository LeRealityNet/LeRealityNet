# Hugging Face pages

What LeRealityNet publishes on the Hugging Face Hub, and how it is built. Publishing needs a write
token for the Movendi organisation (`hf auth login`).

| Hub repository | built from | content |
|---|---|---|
| [Movendi/LeRealityNet](https://huggingface.co/Movendi/LeRealityNet) (model) | `checkpoints/`, `hub/model/README.md`, `LICENSE`, `NOTICE` | the trained models |
| [Movendi/LeRealityNet](https://huggingface.co/spaces/Movendi/LeRealityNet) (Space) | `hub/space/` | the demo: `lrn/demo.py` on five real takes, in Rerun's web viewer (a static page) |
| [Movendi/conveyor-takes](https://huggingface.co/datasets/Movendi/conveyor-takes) (dataset) | Movendi's recordings | the real conveyor takes, in the format of `docs/data_format.md` |

Publish the models and the Space (both start private; making them public is done on the Hub):

```bash
hub/publish.sh models
hub/publish.sh space
```

`hub/publish.sh space` builds the page with `hub/space/build.py` (it needs `pip install -e ".[viz]"
huggingface_hub`): it downloads five takes and the models from the Hub, runs `lrn.demo` on each take
with every model, and keeps the recordings, their scores and Rerun's web viewer (from its npm
package, checksum checked). The page needs no server, so it is a free static Space; Hugging Face
charges organisations for Spaces that run code. Build it from local files instead with
`LRN_CHECKPOINTS=checkpoints LRN_TAKES=PATH/TO/TAKES python hub/space/build.py OUT`, then serve OUT
with any web server (`python -m http.server -d OUT`).

`hub/live/` is the same demo as an interactive Gradio app, where you pick the take and the models.
It needs a Gradio host: a paid organisation plan, a personal Space, or a local run:

```bash
pip install -e ".[viz]" gradio gradio_rerun==0.47.0 huggingface_hub
LRN_CHECKPOINTS=checkpoints LRN_TAKES=PATH/TO/TAKES python hub/live/app.py
```

It installs LeRealityNet from the commit named in `hub/live/requirements.txt`.
