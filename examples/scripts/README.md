# Making a video from a script

`generate_video_script.py` turns a written script into one video. Each shot in the
script is generated with the Diffusion Forcing (DF) model. A shot that continues
the previous one is made by extending the previous clip, so the action carries
over. A shot marked `[cut]` starts fresh. All shots are then joined into one file.

## Script format

Plain text (`.txt` or `.md`). Each paragraph is one shot.

```
# Lines starting with "#" are comments.
STYLE: cinematic, 35mm film, soft warm evening light

[5s] A woman in a red coat walks slowly along a rainy harbour at dusk.

[4s] She stops at the iron railing and looks out over the water.

[cut] [3s] Close-up of an old white lighthouse, its lamp starting to turn.
```

| Tag at the start of a paragraph | Meaning |
| --- | --- |
| `[5s]` or `[2.5s]` | Shot length in seconds (default 4s) |
| `[97f]` | Shot length in frames |
| `[cut]` | Start a new shot instead of continuing the previous one |
| `[image: frame.png]` | Start the shot from an image (path is relative to the script) |

`STYLE:` lines add the same words to every shot's prompt so the look stays
consistent. Lengths are rounded to what the model accepts (4k+1 frames, at
least 17).

A JSON script works too; see `harbour.json`.

## Running it

Check how the script will be split first. This loads no model and needs no GPU:

```shell
python generate_video_script.py --script examples/scripts/harbour.txt --dry_run
```

Then generate it on one GPU:

```shell
python generate_video_script.py --script examples/scripts/harbour.txt \
    --resolution 540P --offload --teacache --use_ret_steps --seed 42
```

Output goes to `result/<script name>/`:

- `<script name>.mp4`: the whole video
- `shots/shot_001.mp4`, ...: each shot on its own
- `shots.json`: the prompt, length, seed and clip for each shot

If a run stops part way, run the same command with `--resume` to keep the shots
already made. To redo one shot, delete its clip and rerun with `--resume`
(shots after it that continue from it should be deleted too).

Useful options: `--model_id` to pick a bigger DF model (for example
`Skywork/SkyReels-V2-DF-14B-540P`), `--portrait` for 9:16, `--prompt_enhancer`
to expand each shot's prompt, and `--seed` (shot N uses seed + N). Multi-GPU
(`--use_usp`) is not supported by this script yet.

## Tests

The script parser has tests that run without a GPU:

```shell
pip install pytest
python -m pytest tests
```
