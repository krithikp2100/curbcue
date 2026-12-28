# CurbCue

Estimates the distance to the curb from photos taken while walking towards it, and signals STOP on reaching it.
It finds the street edge, with or without a crosswalk. It does not detect crosswalks or traffic.
This is a research prototype: do not rely on it for safety.

## Run
```
uv sync
uv run python estimate.py                  # every walk in data/
uv run python estimate.py data/corner_G    # one walk
uv run python test_tracker.py              # logic checks
```
Uses an NVIDIA GPU if there is one, otherwise the CPU.

## Input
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

- `is_curb_line` is the ground truth. It is only used for scoring, never for estimating, and real input can leave it out.
  With no `yes` in a walk, estimates are printed without a score.
- Photos are processed in order of `distance_from_first_m`. In corners C to F, photo 1 was taken nearest the curb.
- `photo`, `taken_at` and `roll_deg` are recorded but not used by the estimate.

## How it works
1. A small network (`model.py`, weights in `weights/best.pt`) labels each pixel's surface and marks the street edge.
2. Camera height and tilt turn the edge's position in the image into a distance along the ground.
3. `tracker.py` remembers the edge and subtracts the distance walked, because the edge drops out of view about 2 m away.

## Limits
- The ground is assumed level, so distances read short on a downhill approach, mostly beyond 8 m.
- The focal length is assumed to be 26 mm (35 mm equivalent). Change `FOCAL_35MM` in `estimate.py` for another camera.
- Pedestrians blocking the view are not handled.
