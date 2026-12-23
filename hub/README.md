# Hugging Face pages

What LeRealityNet publishes on the Hugging Face Hub, and how it is built. Publishing needs a write
token for the Movendi organisation (`hf auth login`).

| Hub repository | built from | content |
|---|---|---|
| [Movendi/LeRealityNet](https://huggingface.co/Movendi/LeRealityNet) (model) | `checkpoints/`, `hub/model/README.md`, `LICENSE`, `NOTICE` | the trained models |
| [Movendi/LeRealityNet](https://huggingface.co/spaces/Movendi/LeRealityNet) (Space) | `hub/space/` | the demo: `lrn/demo.py` on real takes, in the Rerun viewer |
| [Movendi/conveyor-takes](https://huggingface.co/datasets/Movendi/conveyor-takes) (dataset) | Movendi's recordings | the real conveyor takes, in the format of `docs/data_format.md` |

Publish the models and the Space (both start private; making them public is done on the Hub):

```bash
hub/publish.sh models
hub/publish.sh space
```

Run the Space locally, with the repository's checkpoints and a folder of extracted takes:

```bash
pip install -e ".[viz]" gradio gradio_rerun==0.47.0 huggingface_hub
LRN_CHECKPOINTS=checkpoints LRN_TAKES=PATH/TO/TAKES python hub/space/app.py
```

The Space installs LeRealityNet from the commit named in `hub/space/requirements.txt`.
