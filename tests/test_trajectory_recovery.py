"""
End to end: meteors flown and observed by generate.py, solved by demeteor.trajectory, and compared
with the truth they were made from.

One recovery says little; the sigmas are what a caller will judge a solution by, so these look at
the pulls -- (solved - true) / sigma -- over many meteors, which should be distributed as N(0, 1).
Too wide is a solver that overstates its precision; too narrow, one that throws information away.
"""
import datetime
import math

import numpy as np
import pytest
import yaml
from astropy import units as u
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation
from astropy.time import Time
from demeteor.trajectory import solve

from generate import generate

SEEDS = 40

STRAIGHT = yaml.safe_load(open('config/meteors/ago-arbo.yaml'))
ABLATING = yaml.safe_load(open('config/meteors/ablating-gram.yaml'))
OBSERVERS = [yaml.safe_load(open(f'config/observers/{name}.yaml')) | {'clock_offset': offset}
             for name, offset in (('ago', 0.0), ('arbo', 0.5), ('knm', -0.3))]


def radiant_radec(truth: dict) -> tuple[float, float]:
    """ The true radiant in GCRS, through astropy, independently of the solver's own rotation. """
    epoch = Time(datetime.datetime.fromisoformat(truth['epoch']))
    direction = np.array([truth['radiant'][axis] for axis in 'xyz'])
    far = ITRS(CartesianRepresentation(direction * 1e12 * u.m), obstime=epoch).transform_to(GCRS(obstime=epoch))
    return far.spherical.lon.to_value(u.deg), far.spherical.lat.to_value(u.deg)


@pytest.fixture(scope='module')
def straight_pulls():
    pulls = {'speed': [], 'right_ascension': [], 'declination': [], 'offset': []}
    for seed in range(SEEDS):
        job, truth = generate(STRAIGHT, OBSERVERS, {'fps': 15}, seed=seed)
        result = solve(job)
        pulls['speed'].append((result['speed']['value'] - truth['speed']) / result['speed']['sigma'])
        ra, dec = radiant_radec(truth)
        radiant = result['radiant']
        pulls['right_ascension'].append(((radiant['right_ascension'] - ra + 180) % 360 - 180)
                                        / radiant['sigma_right_ascension'])
        pulls['declination'].append((radiant['declination'] - dec) / radiant['sigma_declination'])
        offsets = {observer['id']: observer['clock_offset'] for observer in truth['observers']}
        for observer in result['observers']:
            if observer['id'] != result['reference']:
                expected = offsets[observer['id']] - offsets[result['reference']]
                pulls['offset'].append((observer['clock']['offset'] - expected) / observer['clock']['sigma'])
    return {name: np.array(values) for name, values in pulls.items()}


@pytest.mark.parametrize('quantity', ['speed', 'right_ascension', 'declination', 'offset'])
def test_the_sigmas_are_honest(straight_pulls, quantity):
    pulls = straight_pulls[quantity]
    # With 40 to 80 samples the spread of a unit normal's sample is known to about 0.1 to 0.15
    assert abs(pulls.mean()) < 0.45, f"{quantity}: mean pull {pulls.mean():+.2f}"
    assert 0.65 < pulls.std() < 1.4, f"{quantity}: pull spread {pulls.std():.2f}"


def test_a_straight_meteor_comes_back_to_a_metre_per_second_and_arcminutes():
    job, truth = generate(STRAIGHT, OBSERVERS, {'fps': 25, 'noise': 0.01}, seed=99)
    result = solve(job)
    assert result['speed']['value'] == pytest.approx(truth['speed'], abs=20)
    solved = np.array([result['radiant']['itrs'][axis] for axis in 'xyz'])
    true = np.array([truth['radiant'][axis] for axis in 'xyz'])
    assert math.degrees(math.acos(np.clip(solved @ true, -1, 1))) < 0.05


def test_a_decelerating_meteor_keeps_its_radiant_and_averages_its_speed():
    # The solver's constant speed is the wrong model for it, which is the point: the geometry needs
    # no speed, so the radiant survives, and the speed lands inside what the meteor actually flew
    job, truth = generate(ABLATING, OBSERVERS, {'fps': 15}, seed=5)
    result = solve(job)
    solved = np.array([result['radiant']['itrs'][axis] for axis in 'xyz'])
    true = np.array([truth['radiant'][axis] for axis in 'xyz'])
    assert math.degrees(math.acos(np.clip(solved @ true, -1, 1))) < 0.2
    assert 0.8 * truth['speed'] < result['speed']['value'] < truth['speed']
    heights = [point['height'] for observer in truth['observers'] for point in observer['points']]
    assert min(heights) - 1000 < result['end']['height'] < result['begin']['height'] < max(heights) + 1000
