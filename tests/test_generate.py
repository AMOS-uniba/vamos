"""
generate.py: a meteor flown once and observed from several sites, as a solver's job and the truth.
"""
import datetime

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from generate import generate, location_of, topocentric
from tests.test_flight import CONFIG

AGO = {'name': 'AGO', 'location': {'latitude': 48.372763, 'longitude': 17.273933, 'altitude': 580}}
ARBO = {'name': 'ARBO', 'location': {'latitude': 48.323447, 'longitude': 18.368468, 'altitude': 244}}
#: The other side of the planet, which sees nothing
ANTIPODE = {'name': 'ANT', 'location': {'latitude': -48.37, 'longitude': -162.63, 'altitude': 0}}

EXACT = {'noise': 0.0, 'magnitude_noise': 0.0}


def parse(text):
    return datetime.datetime.fromisoformat(text)


def test_the_documents():
    job, truth = generate(CONFIG, [AGO, ARBO], seed=1)
    assert job['format'] == 'amos-trajectory-job/1'
    assert truth['format'] == 'vamos-trajectory-truth/1'
    assert [observer['id'] for observer in job['observers']] == ['AGO', 'ARBO']
    assert job['observers'][0]['location'] == {'latitude': 48.372763, 'longitude': 17.273933, 'height': 580.0}
    assert truth['speed'] == pytest.approx(np.linalg.norm([-8682, 28657, -2755]))
    assert all(point['sigma'] == 0.02 for point in job['observers'][0]['points'])


def test_without_noise_the_job_is_the_truth_seen_from_the_site():
    job, truth = generate(CONFIG, [AGO], EXACT, seed=1)
    for reported, true in zip(job['observers'][0]['points'], truth['observers'][0]['points'], strict=True):
        assert reported['altitude'] == pytest.approx(true['altitude'], abs=1e-12)
        assert reported['azimuth'] == pytest.approx(true['azimuth'], abs=1e-9)


def test_the_noise_is_the_one_asked_for():
    job, truth = generate(CONFIG, [AGO], {'noise': 0.05, 'fps': 2000}, seed=1)
    reported, true = job['observers'][0]['points'], truth['observers'][0]['points']
    difference = np.array([r['altitude'] - t['altitude'] for r, t in zip(reported, true, strict=True)])
    assert np.std(difference) == pytest.approx(0.05, rel=0.1)


def test_a_reported_time_is_the_true_time_less_the_offset():
    job, truth = generate(CONFIG, [AGO | {'clock_offset': 0.75}], seed=1)
    for reported, true in zip(job['observers'][0]['points'], truth['observers'][0]['points'], strict=True):
        assert (parse(true['time']) - parse(reported['time'])).total_seconds() == pytest.approx(0.75, abs=1e-6)
    assert truth['observers'][0]['clock_offset'] == 0.75


def test_each_observer_samples_its_own_frame_grid():
    job, _ = generate(CONFIG, [AGO | {'fps': 10}, ARBO | {'fps': 30}], seed=1)
    steps = [np.diff([parse(p['time']).timestamp() for p in observer['points']]) for observer in job['observers']]
    assert np.median(steps[0]) == pytest.approx(0.1, abs=1e-6)
    assert np.median(steps[1]) == pytest.approx(1 / 30, abs=1e-6)


def test_dropped_frames_are_missing():
    full, _ = generate(CONFIG, [AGO], seed=1)
    dropped, _ = generate(CONFIG, [AGO], {'dropout': 0.5}, seed=1)
    assert len(dropped['observers'][0]['points']) < 0.75 * len(full['observers'][0]['points'])


def test_an_observer_that_sees_nothing_is_left_out():
    job, truth = generate(CONFIG, [AGO, ANTIPODE], seed=1)
    assert [observer['id'] for observer in job['observers']] == ['AGO']
    assert [observer['id'] for observer in truth['observers']] == ['AGO']


def test_a_seed_makes_it_reproducible():
    assert generate(CONFIG, [AGO, ARBO], seed=7) == generate(CONFIG, [AGO, ARBO], seed=7)
    assert generate(CONFIG, [AGO, ARBO], seed=7) != generate(CONFIG, [AGO, ARBO], seed=8)


def test_topocentric_is_the_local_east_north_up_frame():
    # Independent of astropy's frame machinery: the meteor's offset from the site, rotated into the
    # site's geodetic east-north-up. A solver does exactly this, so the two must agree.
    location = location_of(AGO)
    target = np.array([[location.x.to_value(u.m) + 30e3, location.y.to_value(u.m) - 20e3,
                        location.z.to_value(u.m) + 90e3]])
    seen = topocentric(target, Time(['2025-10-01T20:20:20']), location)

    lat, lon = np.radians(AGO['location']['latitude']), np.radians(AGO['location']['longitude'])
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    offset = target[0] - np.array([location.x.to_value(u.m), location.y.to_value(u.m), location.z.to_value(u.m)])
    e, n, z = offset @ east, offset @ north, offset @ up
    assert seen.alt.to_value(u.deg)[0] == pytest.approx(np.degrees(np.arctan2(z, np.hypot(e, n))), abs=1e-6)
    assert seen.az.to_value(u.deg)[0] == pytest.approx(np.degrees(np.arctan2(e, n)) % 360, abs=1e-6)
