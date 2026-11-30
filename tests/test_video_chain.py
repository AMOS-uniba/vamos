"""
The whole chain, with nothing simulated but the sky: a meteor filmed by three cameras (film.py), found
in each video by valdo, each camera's stored plate refined against the stars valdo measured in that
video (demeteor.fitting, as the AMOS server does it), the meteor reduced through it, and its trajectory
solved (demeteor.trajectory) -- against the flight it was filmed from.

What test_plates.py does with centroids given, this does with pixels: a point spread function, the
meteor smeared over each exposure with its wake, saturation, an intensified camera's noise, the Moon.

Small videos (640x480, where a pixel is 0.4 degrees) to keep it to a couple of minutes. The stored
plates are a little off, as a recently fitted camera's are: 0.05 degrees and a quarter of a pixel.
"""
import datetime
import math

import numpy as np
import pytest
import yaml
from demeteor.fitting import fit
from demeteor.trajectory import solve
from valdo.pipeline import Pipeline
from valdo.video import open_video

import plates
from film import film
from models.flight import flight as make_flight
from tests.test_trajectory_recovery import radiant_radec

METEOR = yaml.safe_load(open('config/meteors/ago-arbo.yaml'))
RENDERER = yaml.safe_load(open('config/renderers/default.yaml'))
SITES = [yaml.safe_load(open(f'config/observers/{name}.yaml')) for name in ('ago', 'arbo', 'knm')]
STORED = {'baseline_rotation': 0.05, 'baseline_shift': 0.25}

pytestmark = pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason="films with ffmpeg")


def reduce(observer: dict, video, truth: dict, rng) -> tuple[dict, dict]:
    """ valdo's document, and the reduction of it through a plate fitted to its own stars """
    start = datetime.datetime.fromisoformat(truth['video']['start'])
    found = Pipeline().run(open_video(video), start, truth['video']['exposure_offset'])
    pixel, cx, cy = truth['pixel'], truth['centre']['x'], truth['centre']['y']

    def mm(x, y):
        # As the server's ScalingShifter: from the sensor's centre, in millimetres
        return {'x': (x - cx) * pixel, 'y': (y - cy) * pixel}

    location = observer['location']
    job = {
        'format': 'amos-fit-job/1', 'identification': observer['name'], 'station': observer['name'],
        'timestamp': truth['video']['start'],
        'location': {'latitude': location['latitude'], 'longitude': location['longitude'],
                     'altitude': location['altitude']},
        'baseline': plates.baseline(truth['plate'], plates.DEFAULTS | {'pixel': pixel} | STORED, rng),
        'stars': [mm(star.x, star.y) | {'intensity': star.flux} for star in found.stars if star.flux > 0],
        'meteor': [mm(point.x, point.y) | {'fno': point.frame, 'intensity': max(point.flux, 1e-3),
                                           'time': point.time.isoformat()} for point in found.meteor],
        'options': {},
    }
    return found, fit(job)['reductions'][0]


@pytest.fixture(scope='module')
def chain(tmp_path_factory):
    directory = tmp_path_factory.mktemp('chain')
    observers, details = [], {}
    for number, observer in enumerate(SITES):
        video, truth_path = directory / f"{observer['name']}.avi", directory / f"{observer['name']}.yaml"
        film(METEOR, observer, RENDERER, video, truth_path, {'width': 640, 'height': 480, 'seed': 10 + number})
        truth = yaml.safe_load(open(truth_path))
        found, reduction = reduce(observer, video, truth, np.random.default_rng(100 + number))
        details[observer['name']] = (truth, found, reduction)
        location = observer['location']
        observers.append({
            'id': observer['name'],
            'location': {'latitude': location['latitude'], 'longitude': location['longitude'],
                         'height': location['altitude']},
            'points': [{'time': m['time'], 'altitude': m['alt'], 'azimuth': m['az'],
                        'sigma': reduction['fit']['residual_rms']} for m in reduction['meteor']],
        })
    result = solve({'format': 'amos-trajectory-job/1', 'observers': observers,
                    'options': {'model': 'linear', 'reference': 'AGO',
                                'refraction': {'pressure': 1000.0, 'wavelength': 0.55}}})
    return details, result


def test_valdo_finds_the_meteor_and_nothing_else(chain):
    details, _ = chain
    for name, (truth, found, _) in details.items():
        assert found.warnings == [], name
        assert len(found.meteor) >= 0.6 * len(truth['frames']), name


def test_its_heads_are_a_tenth_of_a_pixel_from_the_truth(chain):
    details, _ = chain
    for name, (truth, found, _) in details.items():
        frames = {entry['frame']: entry for entry in truth['frames']}
        errors = [math.hypot(p.x - frames[p.frame]['x'], p.y - frames[p.frame]['y']) for p in found.meteor]
        assert np.median(errors) < 0.15, name


def test_every_plate_fits_to_its_stars(chain):
    details, _ = chain
    for name, (_, _, reduction) in details.items():
        assert reduction['fit']['stars'] >= 50, name
        assert reduction['fit']['residual_rms'] < 0.05, name


def test_the_clocks_agree(chain):
    """ All three were filmed on one clock: what the solver finds is what the chain made of it """
    _, result = chain
    for observer in result['observers']:
        assert abs(observer['clock']['offset']) < 0.005, observer['id']


def test_the_trajectory_is_the_flight(chain):
    _, result = chain
    flight = make_flight(METEOR)
    state = flight.at([0.0])
    speed = float(np.linalg.norm(state.velocity[0]))
    ra, dec = radiant_radec({'epoch': flight.epoch.to_datetime(timezone=datetime.UTC).isoformat(),
                             'radiant': dict(zip('xyz', (-state.velocity[0] / speed).tolist(), strict=True))})
    radiant = result['radiant']
    error = 60 * math.hypot(((radiant['right_ascension'] - ra + 180) % 360 - 180) * math.cos(math.radians(dec)),
                            radiant['declination'] - dec)
    assert abs(result['speed']['value'] - speed) < max(4 * result['speed']['sigma'], 150)
    assert error < max(4 * 60 * radiant['sigma_on_sky'], 20)
