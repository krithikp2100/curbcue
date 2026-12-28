# CurbCue

Estimates the distance to the curb from photos taken while walking towards it, and warns as it gets close.
It finds the street edge, with or without a crosswalk. It does not detect crosswalks or traffic.
This is a research prototype: do not rely on it for safety.

## Run
```
uv sync
uv run python estimate.py                  # every walk in data/
uv run python estimate.py data/corner_G    # one walk
uv run python estimate.py --pedestrians    # for walks with people in the way
uv run python test_tracker.py              # logic checks
uv run python test_pedestrians.py
uv run python test_scoring.py
```
Uses an NVIDIA GPU if there is one, otherwise the CPU.

## Alerts
| Label | When |
|---|---|
| `APPROACHING` | the curb is more than 3 m and up to 8 m away |
| `CAUTION` | the curb is within 3 m or already passed, or there is road at the walker's feet |
| `NOT SURE` | the curb has not been seen yet on this walk |
| `VIEW BLOCKED` | with `--pedestrians`: people hide the path and the curb may be near |

There is no label beyond 8 m, or when a curb seen earlier is lost from view while still far away.
There is no separate signal for reaching the curb. The limits are set at the top of the alert code in `tracker.py`.

## Input
The test photos are not in this repository. Put a walk's photos next to its `measurements.csv` before running.

One folder per walk, holding the photos and a `measurements.csv` with one row per photo:

| Column | Meaning |
|---|---|
| `photo`, `file` | photo number and file name |
| `taken_at` | time taken (UTC) |
| `camera_height` | calibrated camera height above the ground, metres |
| `pitch_deg` | camera tilt, degrees; negative is downwards |
| `roll_deg` | camera roll, degrees |
| `distance_m` | distance moved since the previous photo of the walk, metres; 0 for the first |
| `distance_from_first_m` | distance from where the walk started, metres |
| `is_curb_line` | test data only: `yes` for the photo taken at the curb line, otherwise `no` |

- `is_curb_line` is the only ground truth. It is used for scoring, never for estimating, and real input can leave it out.
  A walk passes if `CAUTION` comes on in any photo before the marked one. `VIEW BLOCKED` does not count as a pass; the
  number of photos with it is printed. With no `yes`, the walk is not scored.
- The score does not check the distances. Each result also says how far before the line `CAUTION` came on, because an
  alert that is always on would pass too.
- Photos are processed in order of `distance_from_first_m`. In corners C to F, photo 1 was taken nearest the curb.
- `photo`, `taken_at` and `roll_deg` are recorded but not used by the estimate.

## How it works
1. A small network (`model.py`, weights in `weights/best.pt`) labels each pixel's surface and marks the street edge.
2. Camera height and tilt turn the edge's position in the image into a distance along the ground.
3. `tracker.py` remembers the edge and subtracts the distance walked, because the edge drops out of view about 2 m away.

## People in the way
`--pedestrians` switches to a second estimator (`pedestrians.py`). It detects people, ignores edges touching them, and
keeps the curb as a line on the ground that moves closer as the walker does. It prints `VIEW BLOCKED` when the curb may
be near but cannot be located. You choose the estimator; nothing switches between them automatically.
- The first run downloads two pretrained detectors, about 430 MB. They are too heavy for a phone.
- It was tested with rendered people added to photos, not with real people at the curb. Dense crowds are unsolved.
- After far sightings that disagree, it can hold on to a wrong line and read several metres short. This happens in corner_G,
  from about 7 m before the end of the walk, and depends on differences of 1-2 cm in the recorded movement.

### Test photos with people
`sim/add_people.py` renders 3D figures standing at the curb into a walk's photos: one person, a group of 5 and a crowd
of 26. It needs an NVIDIA RTX GPU and the downloads described under Dataset generators.
```
uv run --group sim python sim/add_people.py data/corner_I
uv run python estimate.py --pedestrians data/people/group/corner_I
```
Mark the photo at the curb with `is_curb_line` = `yes` first if you can: it gives scores, and places people more exactly
in the last photos before the curb.

## Dataset generators
Scripts in `sim/` render labelled street scenes with Blender. Run them from the project folder:
```
uv sync --group sim
uv run --group sim python sim/fetch_assets.py                                         # once, about 1 GB
uv run --group sim python sim/generate_v2.py --out data/sim_v2/train --start 20000 --count 40
uv run --group sim python sim/check.py data/sim_v2/train                              # validate labels
uv run --group sim python sim/preview.py data/sim_v2/train preview.png 12             # look at samples
```
Each scene is fixed by its seed, so train, validation and test sets must not share seeds. The current weights were
trained on `generate_v2.py` scenes: train 20000-20199, validation 20200-20224, test 20225-20249.
`generate.py` is the simpler first version, and `generate_v2.py` imports from it. Textures and skies are CC0, from
polyhaven.com.

## Training
After generating a train and a validation set (the current weights used 200 and 25 scenes):
```
uv run python train.py --train data/sim_v2/train --val data/sim_v2/val --out runs/new
```
Needs an NVIDIA GPU. It starts from ImageNet weights, downloaded on the first run (about 21 MB), and keeps the epoch
with the best validation score in `runs/new/best.pt`. Copy that file to `weights/best.pt` to use it.

## Limits
- The ground is assumed level, so distances read short on a downhill approach, mostly beyond 8 m.
- The focal length is assumed to be 26 mm (35 mm equivalent). Change `FOCAL_35MM` in `estimate.py` for another camera.
- The default estimator does not handle people blocking the view; see `--pedestrians`.
