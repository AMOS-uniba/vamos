"""
film.py: a meteor's video and the truth in pixels -- the truth must be where the light is.
"""
import shutil
import subprocess

import numpy as np
import pytest
import yaml
from astropy import units as u
from astropy.time import Time
from demeteor.catalogue import Catalogue
from demeteor.projections.shifters import ScalingShifter

import plates
from film import film, scaled, to_pixels
from generate import location_of
from models.scene import Scene

METEOR = yaml.safe_load(open('config/meteors/ago-arbo.yaml'))
RENDERER = yaml.safe_load(open('config/renderers/default.yaml'))
KNM = yaml.safe_load(open('config/observers/knm.yaml'))
SMALL = {'width': 160, 'height': 120, 'seed': 7}

pytestmark = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason="writes its videos with ffmpeg")


@pytest.fixture(scope='module')
def filmed(tmp_path_factory):
    directory = tmp_path_factory.mktemp('film')
    frames, truth = film(METEOR, KNM, RENDERER, directory / 'a.avi', directory / 'a.yaml', SMALL)
    return directory, frames, truth


def test_a_point_lands_where_the_truth_says():
    """ Scene's own flux, before any noise: its centroid is the truth position, in valdo's convention """
    plate = plates.DEFAULT_PLATE | {'a0': 40.0}
    projection, pixel = scaled(plate, 120, 0.96)
    scaler = ScalingShifter(x0=79.5, y0=59.5, xs=pixel, ys=pixel)
    scene = Scene(160, 120, projection=projection, scaler=scaler, location=location_of(KNM),
                  catalogue=Catalogue.bundled(), time=Time('2025-10-01T20:20:20'), psf={'halo_fraction': 0.0})
    altitude, azimuth = 52.3, 141.7
    scene.add_points(np.array([altitude]) * u.deg, np.array([azimuth]) * u.deg, np.array([1e-9]) * u.W / u.m ** 2)
    rows, columns = np.mgrid[0:120, 0:160]
    total = scene.data.sum()
    # Scene's row index counts up from the bottom, pixel centres at integers
    x = (scene.data * (columns + 0.5)).sum() / total
    y = (scene.data * (rows + 0.5)).sum() / total
    expected = to_pixels(projection, scaler, np.array([altitude]), np.array([azimuth]))
    assert x == pytest.approx(expected[0][0], abs=1e-6)
    assert y == pytest.approx(expected[1][0], abs=1e-6)


def test_the_horizon_falls_where_it_was_asked_to(filmed):
    _, _, truth = filmed
    projection, pixel = scaled(truth['plate'], 120, 0.96)
    scaler = ScalingShifter(x0=79.5, y0=59.5, xs=pixel, ys=pixel)
    x, y = to_pixels(projection, scaler, np.zeros(72), np.arange(0, 360, 5.0))
    radius = np.hypot(x - 80, y - 60)
    assert radius.max() == pytest.approx(0.96 * 60, rel=0.02)


def test_the_video_holds_the_frames(filmed):
    directory, frames, truth = filmed
    raw = subprocess.run([shutil.which('ffmpeg'), '-v', 'error', '-i', str(directory / 'a.avi'), '-f', 'rawvideo',
                          '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    assert np.array_equal(np.frombuffer(raw, np.uint8).reshape(frames.shape), frames)
    assert truth['video']['frames'] == len(frames)
    assert b'Y800' in (directory / 'a.avi').read_bytes()[:400]


def test_the_same_seed_makes_the_same_video(filmed, tmp_path):
    _, frames, _ = filmed
    again, _ = film(METEOR, KNM, RENDERER, tmp_path / 'b.avi', tmp_path / 'b.yaml', SMALL)
    assert np.array_equal(again, frames)


def test_the_head_is_brightest_where_the_truth_says(filmed):
    """ In the frames where the meteor is bright and unclipped, the brightest pixel is next to the truth """
    _, frames, truth = filmed
    checked = 0
    for entry in truth['frames']:
        if entry['saturated'] or entry['flux'] < 300:
            continue
        frame = frames[entry['frame']].astype(float)
        column, row = entry['x'] - 0.5, 120 - entry['y'] - 0.5
        patch = frame[int(row) - 4:int(row) + 5, int(column) - 4:int(column) + 5]
        peak_row, peak_column = np.unravel_index(np.argmax(patch), patch.shape)
        assert abs(peak_row - 4 + (int(row) - row)) <= 2 and abs(peak_column - 4 + (int(column) - column)) <= 2
        checked += 1
    assert checked >= 3


def test_every_measured_moment_is_the_middle_of_an_exposure(filmed):
    _, _, truth = filmed
    assert truth['video']['exposure_offset'] == pytest.approx(truth['video']['exposure'] / 2)
    first = truth['frames'][0]
    assert first['start']['x'] != first['end']['x'] or first['start']['y'] != first['end']['y']


def test_a_real_plate_is_filmed_at_its_own_pixel(tmp_path):
    """
    An observer that gives its fitted plate and its pixel size is filmed through them as they are -- the
    synthetic meteor then lands where the real one did -- not rescaled to put a horizon anywhere
    """
    observer = yaml.safe_load(open('config/observers/lp.yaml'))
    meteor = yaml.safe_load(open('config/meteors/canary-leonid.yaml'))
    _, truth = film(meteor, observer, RENDERER, tmp_path / 'lp.avi', tmp_path / 'lp.yaml',
                    {'width': 160, 'height': 120, 'seed': 3, 'padding': (0.0, 0.0)})
    assert truth['pixel'] == observer['pixel']
    assert truth['plate'] == pytest.approx(observer['plate'])
