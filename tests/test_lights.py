"""
models/lights.py: what is on a meteor camera's video besides meteors and stars, and its truth.

The truth has to be where the light is and say when it is lit, or a classifier trained on it learns
the wrong thing. So each kind is rendered on a small film and the pixels are held to the truth.
"""
import math
import shutil

import numpy as np
import pytest
import yaml

from film import film
from models.lights import Aeroplane, Light, Satellite, angles, blink, path, population, unit

RENDERER = yaml.safe_load(open('config/renderers/default.yaml'))
RENDERER['sky']['moon'] = False      # its glow floods a small frame, and nothing here is about the Moon
KNM = yaml.safe_load(open('config/observers/knm.yaml'))
TIME = '2025-10-01T20:20:20'

needs_ffmpeg = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason="writes its videos with ffmpeg")


def separation(a, b) -> float:
    return math.degrees(math.acos(np.clip(np.dot(a, b), -1, 1)))


def test_a_path_keeps_its_rate_both_ways():
    positions, _ = path(30.0, 120.0, 70.0, 0.8, 0.0, np.array([-2.0, 0.0, 1.0, 3.0]))
    start = unit(30.0, 120.0)
    assert separation(positions[1], start) == pytest.approx(0, abs=1e-9)
    assert separation(positions[0], start) == pytest.approx(1.6, rel=1e-6)
    assert separation(positions[3], start) == pytest.approx(2.4, rel=1e-6)


def test_a_straight_path_is_a_great_circle_and_a_turning_one_is_not():
    times = np.linspace(0, 20, 201)
    for turn, straight in ((0.0, True), (3.0, False)):
        positions, _ = path(30.0, 120.0, 70.0, 1.0, turn, times)
        normal = np.cross(positions[0], positions[100])
        normal /= np.linalg.norm(normal)
        off = np.degrees(np.abs(np.arcsin(positions @ normal))).max()
        assert (off < 1e-6) == straight, off


def test_heading_zero_climbs_and_ninety_runs_along_the_horizon():
    climbing, _ = path(20.0, 50.0, 0.0, 1.0, 0.0, np.array([5.0]))
    along, _ = path(0.0, 50.0, 90.0, 1.0, 0.0, np.array([5.0]))
    assert angles(climbing[0])[0] == pytest.approx(25.0)
    assert angles(climbing[0])[1] == pytest.approx(50.0)
    assert angles(along[0])[0] == pytest.approx(0.0, abs=1e-9)
    assert angles(along[0])[1] == pytest.approx(55.0)


def test_a_strobe_is_on_for_its_flash_once_a_period():
    times = np.arange(0, 10, 0.001)
    on = blink(times, 1.2, 0.06, 0.25)
    assert on.sum() == pytest.approx(9 * 60, abs=9)        # at 0.3, 1.5, ... 9.9 s, 60 ms each
    starts = times[1:][np.diff(on) > 0]
    assert np.diff(starts) == pytest.approx(1.2, abs=0.002)
    assert starts[0] == pytest.approx(0.3, abs=0.002)


def test_an_aeroplane_dims_between_flashes_and_a_satellite_does_not():
    times = np.arange(0, 3, 0.01)
    plane = sum(flux for _, _, flux in Aeroplane(altitude=30, azimuth=10).points(times))
    satellite = sum(flux for _, _, flux in Satellite().points(times))
    assert plane.max() / plane.min() > 10
    assert satellite.max() == pytest.approx(satellite.min())


def test_a_flare_and_the_shadow():
    times = np.arange(0, 4, 0.01)
    plain = Satellite(magnitude=5).points(times)[0][2]
    flared = Satellite(magnitude=5, flare={'time': 1.0, 'magnitude': 1.0, 'width': 0.2}).points(times)[0][2]
    shadowed = Satellite(magnitude=5, shadow={'time': 2.0, 'fade': 0.5}).points(times)[0][2]
    assert flared[100] / plain[100] == pytest.approx(10 ** 1.6, rel=1e-6)
    assert flared[300] == pytest.approx(plain[300], rel=1e-6)
    assert shadowed[150] == pytest.approx(plain[150])
    assert shadowed[260] == 0


def test_a_population_is_reproducible_and_survives_yaml():
    counts = {'satellite': 3, 'aeroplane': 2, 'reflection': 2, 'hot_pixel': 2, 'spike': 1}
    a = population(np.random.default_rng(5), counts, width=160, height=120, duration=3.0)
    b = population(np.random.default_rng(5), counts, width=160, height=120, duration=3.0)
    assert a == b
    assert yaml.safe_load(yaml.safe_dump(a)) == a
    assert [config['kind'] for config in a] == [kind for kind, n in counts.items() for _ in range(n)]
    for config in a:
        Light.from_dict(config)


def test_a_film_without_a_meteor_needs_a_time_and_a_length(tmp_path):
    with pytest.raises(ValueError, match='time'):
        film(None, KNM, RENDERER, tmp_path / 'a.avi', tmp_path / 'a.yaml', {'width': 160, 'height': 120})


# The film: every kind at once, bright enough to measure, on a frame small enough to render quickly.
# 160 px across 180 degrees is about 1.5 degrees a pixel, so the moving ones move fast to show it.
OBJECTS = [
    {'kind': 'satellite', 'altitude': 50, 'azimuth': 200, 'heading': 90, 'rate': 15.0, 'magnitude': -1.0},
    {'kind': 'aeroplane', 'altitude': 35, 'azimuth': 60, 'heading': 0, 'rate': 6.0,
     'lights': [{'magnitude': -2.0, 'period': 0.5, 'flash': 0.05, 'phase': 0.1}]},
    {'kind': 'reflection', 'altitude': 15, 'azimuth': 300, 'magnitude': -1.0, 'flicker': 0.8, 'frequency': 1.0},
    {'kind': 'hot_pixel', 'x': 40.5, 'y': 90.5, 'counts': 120, 'noise': 0},
    {'kind': 'spike', 'rate': 0.3, 'counts': [200, 250]},
]


@pytest.fixture(scope='module')
def filmed(tmp_path_factory):
    directory = tmp_path_factory.mktemp('lights')
    options = {'width': 160, 'height': 120, 'seed': 11, 'time': TIME, 'duration': 2.0, 'objects': OBJECTS}
    frames, truth = film(None, KNM, RENDERER, directory / 'a.avi', directory / 'a.yaml', options)
    return frames, truth


def pixel(frames, index, x, y):
    """ The frame's value at a truth position: the video stores the top row first """
    return int(frames[index, frames.shape[1] - 1 - math.floor(y), math.floor(x)])


def local(frames, index, x, y, radius=1):
    row, column = frames.shape[1] - 1 - math.floor(y), math.floor(x)
    return int(frames[index, max(row - radius, 0):row + radius + 1, max(column - radius, 0):column + radius + 1].max())


def background(frames):
    return np.median(frames, axis=0)


def truth_of(truth, kind):
    [entry] = [entry for entry in truth['objects'] if entry['kind'] == kind]
    return entry['frames']


@needs_ffmpeg
def test_a_film_without_a_meteor_has_no_meteor_truth(filmed):
    frames, truth = filmed
    assert truth['meteor'] is None and truth['frames'] == []
    assert len(frames) == truth['video']['frames'] >= 50
    assert [entry['kind'] for entry in truth['objects']] == [config['kind'] for config in OBJECTS]


@needs_ffmpeg
def test_the_satellite_is_where_the_truth_says_and_moves_steadily(filmed):
    frames, truth = filmed
    entries = truth_of(truth, 'satellite')
    assert len(entries) > 30
    floor = background(frames)
    for entry in entries[::5]:
        x, y = entry['x'], entry['y']
        row, column = frames.shape[1] - 1 - math.floor(y), math.floor(x)
        assert frames[entry['frame'], row, column] > floor[row, column] + 20, entry
    steps = np.hypot(np.diff([e['x'] for e in entries]), np.diff([e['y'] for e in entries]))
    assert steps.std() < 0.1 * steps.mean()
    counts = [e['counts'] for e in entries]
    assert max(counts) == pytest.approx(min(counts), rel=0.2)


@needs_ffmpeg
def test_the_aeroplane_is_bright_only_when_its_strobe_fires(filmed):
    frames, truth = filmed
    entries = truth_of(truth, 'aeroplane')
    # A flash that falls mostly between two exposures leaves only a sliver of light: lit is most of one
    brightest = max(e['counts'] for e in entries)
    lit = [e for e in entries if e['counts'] > brightest / 2]
    dark = [e for e in entries if e['counts'] == 0]
    assert 3 <= len(lit) <= 8 and len(dark) > 20, (len(lit), len(dark))
    assert min(local(frames, e['frame'], e['x'], e['y']) for e in lit) \
        > max(local(frames, e['frame'], e['x'], e['y']) for e in dark) + 30


@needs_ffmpeg
def test_the_reflection_stays_put_and_flickers(filmed):
    frames, truth = filmed
    entries = truth_of(truth, 'reflection')
    assert {(round(e['x'], 6), round(e['y'], 6)) for e in entries} == {(round(entries[0]['x'], 6),
                                                                         round(entries[0]['y'], 6))}
    counts = np.array([e['counts'] for e in entries])
    assert counts.max() / counts.min() > 5
    seen = np.array([local(frames, e['frame'], e['x'], e['y']) for e in entries], dtype=float)
    assert np.corrcoef(counts, seen)[0, 1] > 0.8


@needs_ffmpeg
def test_a_hot_pixel_is_one_pixel_in_every_frame(filmed):
    frames, truth = filmed
    entries = truth_of(truth, 'hot_pixel')
    assert len(entries) == len(frames)
    for index in range(0, len(frames), 7):
        assert pixel(frames, index, 40.5, 90.5) > pixel(frames, index, 42.5, 90.5) + 80
        assert pixel(frames, index, 40.5, 90.5) > pixel(frames, index, 40.5, 92.5) + 80


@needs_ffmpeg
def test_a_spike_is_in_its_own_frame_only(filmed):
    frames, truth = filmed
    entries = [e for e in truth_of(truth, 'spike') if not e.get('part')]
    assert entries
    for entry in entries:
        here = pixel(frames, entry['frame'], entry['x'], entry['y'])
        others = [pixel(frames, index, entry['x'], entry['y']) for index in range(len(frames))
                  if index != entry['frame']]
        assert here > np.median(others) + 100, entry
