"""
End to end, in three steps of difficulty: meteors flown and observed by generate.py, solved by
demeteor.trajectory, compared with the truth they were made from.

1. Exact      no noise and true clocks. A straight meteor is the solver's own model, so it must come
              back to the arithmetic's precision; what is left is the microsecond the times are
              written to. A ballistic one shows the floor of a straight line under gravity.
2. Position   noise on the sky, true clocks. Errors must stay within what the solver claims.
3. Timing     noise on the sky, and the clocks wrong, in three steps:
              a. each clock off by a constant, which the offsets absorb exactly;
              b. each clock also running at its own rate -- a frame rate stated as 25 that is 25.02 --
                 which the 'drift' clock model fits, and the constant one cannot;
              c. every frame stamped with an error of its own, which no clock model can remove and the
                 solver can only weigh: by what it is told, or, as nobody knows it for a real
                 station, by what it estimates from the scatter along the track.

In 2 and 3 a single recovery says little; the sigmas are what a caller will judge a solution by, so
those steps look at the pulls -- (solved - true) / sigma -- over many meteors, which should be N(0, 1).

4. Deceleration  a meteoroid flown through the air by the single-body equations, which a constant
                 speed cannot follow, solved with demeteor's 'ablation' model: the same equations,
                 ASMODEUS's, fitted along the line.

Next, once there is one: vamos to video, Kvant, the YAML, an Identification and a Reduction, with
noise and compression in the video.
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
SITES = ('ago', 'arbo', 'knm')
TRUE_CLOCKS = [yaml.safe_load(open(f'config/observers/{name}.yaml')) for name in SITES]
OFF_CLOCKS = [observer | {'clock_offset': offset} for observer, offset in zip(TRUE_CLOCKS, (0.0, 0.5, -0.3), strict=True)]
DRIFTING = [observer | {'clock_rate': rate} for observer, rate in zip(OFF_CLOCKS, (0.0, 8e-4, -5e-4), strict=True)]
JITTERY = [observer | {'jitter': 0.005} for observer in OFF_CLOCKS]
EXACT = {'noise': 0.0, 'magnitude_noise': 0.0, 'dropout': 0.0}


def vector(mapping):
    return np.array([mapping[axis] for axis in 'xyz'])


def angle(a, b):
    """ Radians, by atan2 of the cross and dot products: acos loses everything below 1e-8 """
    return math.atan2(np.linalg.norm(np.cross(a, b)), a @ b)


def point_errors(result, truth):
    """ Distance of every solved point from where the meteor really was at that moment [m]. """
    true = {observer['id']: observer['points'] for observer in truth['observers']}
    return np.array([math.dist(vector(point), vector(real))
                     for observer in result['observers']
                     for point, real in zip(observer['points'], true[observer['id']], strict=True)])


def time_errors(result, truth):
    """ Each point's corrected time against when the meteor really was there [s], AGO's clock true. """
    true = {observer['id']: observer['points'] for observer in truth['observers']}
    return np.array([(datetime.datetime.fromisoformat(point['corrected_time'])
                      - datetime.datetime.fromisoformat(real['time'])).total_seconds()
                     for observer in result['observers']
                     for point, real in zip(observer['points'], true[observer['id']], strict=True)])


def solve_with(job, clock='offset'):
    """ AGO's clock is the true one in every observer set here, so hold it. """
    job['options'] |= {'clock': clock, 'reference': 'AGO'}
    return solve(job)


def offset_errors(result, truth):
    """ Each clock's fitted offset against the true one, both relative to the reference [s]. """
    true = {observer['id']: observer['clock_offset'] for observer in truth['observers']}
    reference = true[result['reference']]
    return {observer['id']: observer['clock']['offset'] - (true[observer['id']] - reference)
            for observer in result['observers']}


def radiant_radec(truth: dict) -> tuple[float, float]:
    """ The true radiant in GCRS, through astropy, independently of the solver's own rotation. """
    epoch = Time(datetime.datetime.fromisoformat(truth['epoch']))
    far = ITRS(CartesianRepresentation(vector(truth['radiant']) * 1e12 * u.m), obstime=epoch).transform_to(GCRS(obstime=epoch))
    return far.spherical.lon.to_value(u.deg), far.spherical.lat.to_value(u.deg)


def pulls(observers, options, clock='offset'):
    found = {'speed': [], 'right_ascension': [], 'declination': [], 'offset': []}
    for seed in range(SEEDS):
        job, truth = generate(STRAIGHT, observers, {'fps': 15} | options, seed=seed)
        result = solve_with(job, clock)
        found['speed'].append((result['speed']['value'] - truth['speed']) / result['speed']['sigma'])
        ra, dec = radiant_radec(truth)
        radiant = result['radiant']
        found['right_ascension'].append(((radiant['right_ascension'] - ra + 180) % 360 - 180)
                                        / radiant['sigma_right_ascension'])
        found['declination'].append((radiant['declination'] - dec) / radiant['sigma_declination'])
        if clock == 'offset':
            errors = offset_errors(result, truth)
            found['offset'] += [errors[observer['id']] / observer['clock']['sigma']
                                for observer in result['observers'] if observer['id'] != result['reference']]
    return {name: np.array(values) for name, values in found.items()}


def assert_honest(pulls, quantity):
    # With 40 to 80 samples the spread of a unit normal's sample is known to about 0.1 to 0.15
    assert abs(pulls.mean()) < 0.45, f"{quantity}: mean pull {pulls.mean():+.2f}"
    assert 0.65 < pulls.std() < 1.4, f"{quantity}: pull spread {pulls.std():.2f}"


@pytest.fixture(scope='module')
def solved():
    job, truth = generate(STRAIGHT, TRUE_CLOCKS, EXACT, seed=1)
    return solve(job), truth


@pytest.fixture(scope='module')
def position_pulls():
    return pulls(TRUE_CLOCKS, {})


@pytest.fixture(scope='module')
def timing_pulls():
    return pulls(OFF_CLOCKS, {})


@pytest.fixture(scope='module')
def drift_pulls():
    return pulls(DRIFTING, {}, clock='drift')


@pytest.fixture(scope='module')
def jitter_pulls():
    return pulls(JITTERY, {})


@pytest.fixture(scope='module')
def estimated_jitter_pulls():
    """ The realistic case: nobody knows a station's jitter, so the job says nothing of it. """
    return pulls(JITTERY, {'report_time_sigma': False})


class TestExact:
    """ 1. No noise, true clocks: the arithmetic's precision, and the microsecond of the times. """

    def test_the_line_is_the_line(self, solved):
        result, truth = solved
        assert angle(vector(result['radiant']['itrs']), vector(truth['radiant'])) < 1e-11
        assert result['residuals']['rms_angle'] < 1e-10

    def test_the_speed_is_the_speed(self, solved):
        result, truth = solved
        assert result['speed']['value'] == pytest.approx(truth['speed'], abs=1e-8)

    def test_every_point_is_where_the_meteor_was(self, solved):
        assert point_errors(*solved).max() < 1e-6

    def test_the_clocks_agree_to_the_microsecond_they_are_written_to(self, solved):
        # A reported time is ISO 8601 to the microsecond: half of one either way is the floor
        assert max(abs(error) for error in offset_errors(*solved).values()) < 1e-6

    def test_a_ballistic_meteor_shows_the_floor_of_a_straight_line(self):
        # Gravity and the rotating frame bend two seconds of flight by metres: the straight line
        # misses by that, and no further
        job, truth = generate(STRAIGHT | {'model': 'ballistic'}, TRUE_CLOCKS, EXACT, seed=1)
        result = solve(job)
        assert 1e-6 < math.degrees(angle(vector(result['radiant']['itrs']), vector(truth['radiant']))) < 0.05
        assert 0.01 < point_errors(result, truth).max() < 10


class TestPositionNoise:
    """ 2. Noise on the sky, true clocks. """

    @pytest.mark.parametrize('quantity', ['speed', 'right_ascension', 'declination', 'offset'])
    def test_the_sigmas_are_honest(self, position_pulls, quantity):
        assert_honest(position_pulls[quantity], quantity)

    def test_a_straight_meteor_comes_back_to_metres_per_second_and_arcminutes(self):
        job, truth = generate(STRAIGHT, TRUE_CLOCKS, {'fps': 25, 'noise': 0.01}, seed=99)
        result = solve(job)
        assert result['speed']['value'] == pytest.approx(truth['speed'], abs=20)
        assert math.degrees(angle(vector(result['radiant']['itrs']), vector(truth['radiant']))) < 0.05
        assert np.median(point_errors(result, truth)) < 50
        assert max(abs(error) for error in offset_errors(result, truth).values()) < 0.005


class TestClockOffsets:
    """ 3a. Noise on the sky, and each clock off by up to a second: the offsets are fitted too. """

    @pytest.mark.parametrize('quantity', ['speed', 'right_ascension', 'declination', 'offset'])
    def test_the_sigmas_are_honest(self, timing_pulls, quantity):
        assert_honest(timing_pulls[quantity], quantity)

    def test_without_noise_the_offsets_come_back_to_the_microsecond(self):
        job, truth = generate(STRAIGHT, OFF_CLOCKS, EXACT, seed=1)
        result = solve_with(job)
        assert max(abs(error) for error in offset_errors(result, truth).values()) < 1e-6
        assert point_errors(result, truth).max() < 1e-6

    def test_a_decelerating_meteor_keeps_its_radiant_and_averages_its_speed(self):
        # The solver's constant speed is the wrong model for it: the geometry needs no speed, so the
        # radiant survives, and the speed lands inside what the meteor actually flew
        job, truth = generate(ABLATING, OFF_CLOCKS, {'fps': 15}, seed=5)
        result = solve_with(job)
        assert math.degrees(angle(vector(result['radiant']['itrs']), vector(truth['radiant']))) < 0.2
        assert 0.8 * truth['speed'] < result['speed']['value'] < truth['speed']
        heights = [point['height'] for observer in truth['observers'] for point in observer['points']]
        assert min(heights) - 1000 < result['end']['height'] < result['begin']['height'] < max(heights) + 1000


class TestClockRates:
    """ 3b. Clocks that run linearly, each at its own rate: the 'drift' model fits a rate per clock. """

    def test_without_noise_the_drift_model_comes_back_exact(self):
        job, truth = generate(STRAIGHT, DRIFTING, EXACT, seed=1)
        result = solve_with(job, 'drift')
        assert result['speed']['value'] == pytest.approx(truth['speed'], abs=1e-6)
        assert point_errors(result, truth).max() < 1e-6
        assert np.abs(time_errors(result, truth)).max() < 2e-6

    def test_without_noise_the_offset_model_cannot_follow_them(self):
        job, truth = generate(STRAIGHT, DRIFTING, EXACT, seed=1)
        job['options']['jitter'] = 'none'
        result = solve_with(job, 'offset')
        assert abs(result['speed']['value'] - truth['speed']) > 1.0
        assert np.abs(time_errors(result, truth)).max() > 1e-4

    def test_estimating_jitter_the_offset_model_calls_a_drift_jitter(self):
        # What a clock model does not explain is scatter along the track, and the jitter estimate
        # takes it: the drifting clocks get milliseconds of it, the true one none -- a jitter far
        # above what a station should have is a clock the model does not fit
        job, truth = generate(STRAIGHT, DRIFTING, EXACT, seed=1)
        result = solve_with(job, 'offset')
        jitter = {observer['id']: observer['clock']['jitter'] for observer in result['observers']}
        assert jitter['AGO'] < 1e-6
        assert jitter['ARBO'] > 1e-4 and jitter['KNM'] > 1e-4

    @pytest.mark.parametrize('quantity', ['speed', 'right_ascension', 'declination'])
    def test_the_sigmas_are_honest(self, drift_pulls, quantity):
        assert_honest(drift_pulls[quantity], quantity)


class TestTimestampJitter:
    """ 3c. Every frame stamped 5 ms off on its own: nothing removes that, so it has to be weighed. """

    @pytest.mark.parametrize('quantity', ['speed', 'right_ascension', 'declination', 'offset'])
    def test_told_its_size_the_sigmas_are_honest(self, jitter_pulls, quantity):
        assert_honest(jitter_pulls[quantity], quantity)

    @pytest.mark.parametrize('quantity', ['speed', 'right_ascension', 'declination', 'offset'])
    def test_estimating_its_size_the_sigmas_are_honest(self, estimated_jitter_pulls, quantity):
        assert_honest(estimated_jitter_pulls[quantity], quantity)

    def test_the_corrected_times_are_as_good_as_the_stamps(self):
        job, truth = generate(STRAIGHT, JITTERY, {'fps': 25}, seed=3)
        result = solve_with(job)
        assert np.sqrt(np.mean(time_errors(result, truth) ** 2)) == pytest.approx(0.005, rel=0.3)

    def test_not_told_its_size_it_estimates_it(self):
        job, truth = generate(STRAIGHT, JITTERY, {'fps': 25, 'dropout': 0.0}, seed=3)
        for observer in job['observers']:
            del observer['time_sigma']
        result = solve_with(job)
        for observer in result['observers']:
            assert observer['clock']['jitter_estimated']
            assert observer['clock']['jitter'] == pytest.approx(0.005, rel=0.35)

    def test_told_or_estimated_the_speed_claims_the_same_precision(self):
        job, _ = generate(STRAIGHT, JITTERY, {'fps': 25}, seed=3)
        told = solve_with(job)['speed']['sigma']
        for observer in job['observers']:
            del observer['time_sigma']
        assert solve_with(job)['speed']['sigma'] == pytest.approx(told, rel=0.3)

    def test_assuming_none_the_speed_claims_too_much(self):
        job, _ = generate(STRAIGHT, JITTERY, {'fps': 25}, seed=3)
        told = solve_with(job)['speed']['sigma']
        for observer in job['observers']:
            del observer['time_sigma']
        job['options']['jitter'] = 'none'
        assert solve_with(job)['speed']['sigma'] < 0.6 * told

    def test_the_jitter_does_not_bias_the_speed(self):
        # Frames exposed on a grid and stamped with noise make the time the noisy variable, and least
        # squares on it flattens the slope: v sigma_t^2 / var(t), 0.2 % here with fixed weights. The
        # solver's Deming fit must leave no bias beyond three standard errors of the mean.
        jittery = [observer | {'jitter': 0.02} for observer in TRUE_CLOCKS]
        relative = []
        for seed in range(100):
            job, truth = generate(STRAIGHT | {'duration': 2.0}, jittery, {'fps': 25, 'noise': 0.005}, seed=seed)
            relative.append(solve_with(job)['speed']['value'] / truth['speed'] - 1)
        relative = np.array(relative)
        assert abs(relative.mean()) < 3 * relative.std() / math.sqrt(len(relative))


def first_speed(result, truth):
    """ The true speed at the earliest measured point, which is what the ablation model's speed is. """
    points = [point for observer in truth['observers'] for point in observer['points']]
    return min(points, key=lambda point: point['time'])['speed']


class TestDeceleration:
    """ 4. A meteoroid that slows down, and the model that knows it does. """

    def test_without_noise_the_ablation_model_comes_back_to_the_metre(self):
        job, truth = generate(ABLATING, TRUE_CLOCKS, EXACT, seed=1)
        job['options']['model'] = 'ablation'
        result = solve_with(job)
        parameters = result['model']['parameters']
        assert result['residuals']['rms_along'] < 5
        assert result['speed']['value'] == pytest.approx(first_speed(result, truth), abs=1.0)
        # One gram of density 1000, sphere: K = 1.21 / (1e-3^(1/3) 1000^(2/3)); sigma = 0.5 / (2 * 8e6)
        assert parameters['k'] == pytest.approx(1.21 / (0.1 * 100), rel=0.01)
        assert parameters['sigma'] == pytest.approx(0.5 / 16e6, rel=0.01)

    def test_the_constant_speed_cannot(self):
        job, truth = generate(ABLATING, TRUE_CLOCKS, EXACT, seed=1)
        result = solve_with(job)
        assert result['residuals']['rms_along'] > 100
        assert result['speed']['value'] < first_speed(result, truth) - 100

    def test_with_noise_and_clocks_the_entry_speed_is_within_its_sigma(self):
        pulls = []
        for seed in range(12):
            job, truth = generate(ABLATING, OFF_CLOCKS, {'fps': 15}, seed=seed)
            job['options']['model'] = 'ablation'
            result = solve_with(job)
            pulls.append((result['speed']['value'] - first_speed(result, truth)) / result['speed']['sigma'])
        pulls = np.array(pulls)
        assert np.all(np.abs(pulls) < 4)
        assert 0.4 < pulls.std() < 1.8

    def test_resampling_follows_the_flight(self):
        job, truth = generate(ABLATING, TRUE_CLOCKS, EXACT, seed=1)
        job['options']['model'] = 'ablation'
        result = solve_with(job)
        epoch = datetime.datetime.fromisoformat(result['epoch'])
        points = [point for observer in truth['observers'] for point in observer['points']]
        seconds = [(datetime.datetime.fromisoformat(point['time']) - epoch).total_seconds() for point in points]
        positions = __import__('demeteor.trajectory', fromlist=['resample']).resample(result, seconds)
        errors = [math.dist(position, vector(point)) for position, point in zip(positions, points, strict=True)]
        assert max(errors) < 30

