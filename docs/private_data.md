# Optional external data and comparator

The simulation workflows run without external recordings or an external reference model.
Real-data commands require data supplied by the caller; this repository does not include the raw
recordings or the external comparator's implementation or weights.

## Recordings in the documented take format

Prepare the cache and rig metadata from paths you choose, then run the benchmark:

```bash
python -m lrn.conveyor cache PATH/TO/TAKES
python -m lrn.conveyor rig PATH/TO/TAKES PATH/TO/registry.csv
python -m lrn.conveyor bench --split val
```

The take directory needs the selection lists expected by the cache command (`logs/ball_takes.txt`
and `logs/egg_takes.txt`), the recordings, and their completion markers. The registry supplies the
motor state and object for each recording. The generated cache and rig metadata live under `out/`.
The default model selection is hold, constant velocity, Kalman constant velocity and v3. It does
not import or load an external reference model.

## External release dataset

The release adapter reads an explicitly selected NPZ file:

```bash
python -m lrn.conveyor bench --source release --release-data PATH/TO/release.npz --models const_vel v3
```

The adapter expects `segment_start`, `segment_count`, `object_type_code`, `split_label`, `time_s`,
`centers`, `quality` and `belt_state_code` arrays. It retains the documented historical split and
rig calibration used for the stored results. Arbitrary recordings should use the take-format
workflow instead. An NPZ path is required whenever `--source release` is selected; no home-directory
location, environment variable or sibling repository is searched. Missing files produce an error
naming the option. `--release-data` with `--source ours` is rejected rather than ignored.

On the corrected release branch, the same explicit input reaches the v4 training interfaces:

```bash
python -m lrn.start train --release-data PATH/TO/release.npz
python -m lrn.start e2e --source release --release-data PATH/TO/release.npz
```

For the Python API, pass `release_data=Path(...)` to `conveyor.bench`, `conveyor.finetune_v4`,
`start.train` and `start.train_e2e`; pass `path=Path(...)` to `conveyor.load_release`.
The v4 commands require their previously trained base checkpoints.

On `experiment/v5-physics-residual`, v5 training also takes the dataset explicitly:

```bash
python -m lrn.residual train --seed 0 --release-data PATH/TO/release.npz
```

Its Python API accepts `release_data=Path(...)`. The v5 checkpoints and training logs are retained
unchanged in history and on the experimental branch; they were trained on real-data windows.

## Optional external comparator

Opt in by including `team` in `--models` and specifying all its inputs:

```bash
python -m lrn.conveyor bench --source release --release-data PATH/TO/release.npz \
  --models const_vel team --team-model PATH/TO/model.py \
  --team-checkpoints PATH/TO/seed0.pt PATH/TO/seed1.pt PATH/TO/seed2.pt \
  --team-base PATH/TO/base.pt
```

The supplied Python module is executed and must provide `load_checkpoint(checkpoint_path,
base_checkpoint_path)`. Use the intended, trusted implementation. Its returned models must support
the interface called by `conveyor.TeamModel.forecast`. No filenames or repository layout are assumed.
For the Python API, construct `TeamModel(model_file, checkpoints, base_checkpoint)` or pass
`team_model`, `team_checkpoints`, and `team_base` to `conveyor.bench`.

The generic `team_reference_x3` result label identifies the historical three-model ensemble.
A newly supplied ensemble is labeled by its checkpoint count. This remains a comparison with
external work, not a claim that its implementation was authored or distributed by this project.
Input options for the comparator are rejected unless `team` is selected.

## Retained results and media

Recording IDs, measured results, fitted physical parameters, v5 weights and logs, and real-data
media are retained by the owner's current instruction. Internal project names and model labels were
generalized; numerical results, recording identifiers and media bytes were not altered. Retaining
these artifacts locally does not publish them. The hosted README video link still needs replacement
or removal before launch; its unauthenticated availability check returned 404.
