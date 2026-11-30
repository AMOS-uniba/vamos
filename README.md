Virtual All-sky Meteor Observation Simulator

## What
A software suite that simulates meteoroid re-entry,
light emission, observation geometry and instrumental effects.
Light coming from the stars, area sources, Sun and the Moon is also included.

## Why
Because we thought it would be easy. It was not.

## Trajectory jobs

`generate.py` flies a meteor (`config/meteors/*.yaml`, with a flight `model`: `linear`, `ballistic`
or `ablation`, see `models/flight.py`) past several observers (`config/observers/*.yaml`) and writes
what demeteor's trajectory solver takes, `amos-trajectory-job/1`, and the truth it was made from:

```bash
python generate.py config/meteors/ago-arbo.yaml config/observers/{ago,arbo,knm}.yaml \
    --seed 1 --noise 0.02 -o job.yaml -t truth.yaml
```

Each observer has its own frame rate and phase, and its camera's failings can be added: frames
dropped, a clock that is off (`clock_offset`), runs fast (`clock_rate`) or stamps each frame with an
error of its own (`jitter`).

The directions are measured in one of two ways (`astrometry`):

- **`direct`** (default): the true altitude and azimuth plus Gaussian noise of `--noise` degrees.
  The camera's plate is perfect, and its only failing is scatter.
- **`plate`** (`--plates`): as a camera measures them (`plates.py`). Catalogue stars and the meteor
  are put on each observer's sensor by its true Borovička plate, as centroids with noise in pixels,
  apparent positions refracted as the catalogue's are. demeteor.fitting then refines the camera's
  stored plate, a little off the true one, against those stars -- the same code the AMOS server
  runs -- and the meteor is reduced through the result. Each point's sigma is the fit's residual,
  as the server sends it, and the job asks the solver to remove the refraction. The trail's centroid
  can lag the head (`centroid_lag`). Video, detection, vignetting and saturation are left out: the
  dots are centroids from the start.

`tests/test_trajectory_recovery.py` and `tests/test_plates.py` solve such jobs and hold the
answers against the truth; their docstrings say what each step of difficulty showed.

## Videos with truth in pixels

`film.py` renders the same flight on video, as one observer's camera records it: through that
observer's true plate (`plates.py`), refracted as the stars are, with the catalogue's stars, the sky,
the Moon, the meteor smeared over each exposure and its wake, and the camera's noise. The frames go to
FFmpeg as uncompressed Y800 in an AVI, as a station writes them (or FFV1, or H.264 at a given CRF).

```bash
python film.py config/meteors/ago-arbo.yaml config/observers/knm.yaml config/renderers/default.yaml \
    -o knm.avi -t knm.yaml --seed 1 [--size 640x480]
```

`vamos-video-truth/1` gives, per frame, the head at the middle of the exposure in pixels (x right, y up
from the bottom edge, pixel centres at halves: the `amos-identification/1` convention), where it was
at the start and end of the exposure, its prompt light in counts before noise, and whether anything
near it was clipped; the stars drawn; the plate, the pixel size and the flight. Frames are stamped at
the start of their exposure. The same seed gives the same video. A frame smaller than the renderer's
turns the gain down by the pixel's area, so the sky sits where it does at full size.
