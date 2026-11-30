"""
A meteor measured through plates fitted to the stars in the same frame (plates.py), and solved.

test_trajectory_recovery.py gives the solver each point's true direction plus noise on the sky. Here
the points come as a camera's do: star and meteor centroids on the sensor, a plate refined against
the stars by demeteor.fitting from a stored plate a little off, and the meteor reduced through it.
What is learnt:

- **Exactly, it closes.** No noise and the stored plate right: the plates fit to 1e-13 degrees, and
  the trajectory comes back to a millimetre per second -- provided the solver is told to remove the
  refraction the stars were fitted with. Not told, the speed is 7 m/s out and every point 80 m.
- **A good plate's own error is small.** Fitted to ~190 stars with 0.2 px centroids, it leaves the
  meteor 0.007 degrees out (0.02 at worst) and the radiant half an arcminute. The centroid noise of the meteor itself,
  not the plate, is what sets the precision.
- **The radiant's sigma is about a quarter too small** under pixel noise, and the speed's is right.
  The solver weighs all of a job's points by one sigma, and pixel noise is neither the same in every
  direction on the sky nor the same across the sensor. Pinned, not fixed.
- **The fit refines a plate; it does not find one.** A stored plate half a degree off runs into
  demeteor.fitting's `mask_distant` and lands degrees out. Its residual says so, and the solver,
  given it as that station's sigma, all but ignores the station.
- **A trail centroid behind the head** is invisible if every station's lags alike -- the speed and the
  radiant are exact, and the whole meteor is solved v times the lag back along its track -- and is a
  clock offset if one station's lags more than the others'.
"""
import math

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation
from astropy.time import Time
from demeteor.catalogue import Catalogue
from demeteor.trajectory import solve
from demeteor.trajectory.documents import Refraction

import plates
from generate import generate, topocentric
from tests.test_trajectory_recovery import STRAIGHT, TRUE_CLOCKS, offset_errors, point_errors, radiant_radec

EXACT = {'star_noise': 0.0, 'meteor_noise': 0.0, 'baseline_rotation': 0.0, 'baseline_shift': 0.0,
         'baseline_scale': 0.0}
AGO = TRUE_CLOCKS[0]
WHEN = Time('2024-09-25T21:56:37')
REALISTIC_SEEDS = 24


def through_plates(observers=TRUE_CLOCKS, plates_options=None, *, seed, reference='AGO', **options):
    job, truth = generate(STRAIGHT, observers,
                          {'astrometry': 'plate', 'fps': 15, 'plates': plates_options or {}} | options, seed=seed)
    job['options'] |= {'reference': reference}
    return job, truth


def radiant_error_arcmin(result, truth):
    ra, dec = radiant_radec(truth)
    radiant = result['radiant']
    return 60 * math.hypot(((radiant['right_ascension'] - ra + 180) % 360 - 180) * math.cos(math.radians(dec)),
                           radiant['declination'] - dec)


class TestRefraction:
    def test_it_refracts_the_meteor_as_astropy_would(self):
        """ The same refraction astropy's AltAz applies given the catalogue's pressure and wavelength """
        from astropy.coordinates import ITRS, CartesianRepresentation
        location = EarthLocation.from_geodetic(17.27 * u.deg, 48.37 * u.deg, 580 * u.m)
        site = np.array([location.x.value, location.y.value, location.z.value])
        position = site + np.array([[50e3, 20e3, 90e3], [150e3, -80e3, 40e3]])
        itrs = ITRS(CartesianRepresentation((position - site).T * u.m), obstime=Time([WHEN, WHEN]), location=location)
        geometric = topocentric(position, Time([WHEN, WHEN]), location).alt.degree
        apparent = itrs.transform_to(AltAz(obstime=Time([WHEN, WHEN]), location=location, pressure=1000 * u.hPa,
                                           obswl=0.55 * u.micron)).alt.degree
        assert np.all(apparent - geometric > 5 / 3600)
        assert np.max(np.abs(plates.refract(geometric) - apparent)) * 3600e3 < 1.0     # milliarcseconds

    def test_it_refracts_as_the_catalogue_refracts_the_stars(self):
        location = EarthLocation.from_geodetic(AGO['location']['longitude'] * u.deg,
                                               AGO['location']['latitude'] * u.deg, AGO['location']['altitude'] * u.m)
        apparent = Catalogue.bundled().altaz(location, WHEN, masked=False)
        geometric = apparent.transform_to(AltAz(obstime=WHEN, location=location, pressure=0 * u.Pa))
        above = geometric.alt.degree > 10
        difference = plates.refract(geometric.alt.degree[above]) - apparent.alt.degree[above]
        assert np.max(np.abs(difference)) * 3600e3 < 1e-3       # milliarcseconds

    def test_the_solver_takes_it_out_again(self):
        altitude = np.linspace(5, 90, 50)
        assert np.max(np.abs(Refraction(**plates.REFRACTION).geometric(plates.refract(altitude)) - altitude)) < 1e-10


@pytest.fixture(scope='module')
def exact():
    job, truth = through_plates(plates_options=EXACT, seed=3, noise=0.0, magnitude_noise=0.0)
    return job, truth, solve(job)


class TestExact:
    def test_the_plates_fit_to_the_arithmetic(self, exact):
        _, truth, _ = exact
        for observer in truth['observers']:
            assert observer['plate']['residual_rms'] < 1e-10
            assert observer['plate']['meteor_rms'] < 1e-10

    def test_the_job_says_what_to_unrefract(self, exact):
        job, _, _ = exact
        assert job['options']['refraction'] == {'pressure': 1000.0, 'wavelength': 0.55}

    def test_the_trajectory_closes(self, exact):
        _, truth, result = exact
        assert abs(result['speed']['value'] - truth['speed']) < 0.01
        assert np.max(point_errors(result, truth)) < 1e-6

    def test_left_refracted_it_does_not(self, exact):
        """ What skipping the unrefraction costs: TRAJECTORY_REFRACTION on the server is not optional """
        job, truth, _ = exact
        options = {key: value for key, value in job['options'].items() if key != 'refraction'}
        result = solve(job | {'options': options})
        assert 3 < abs(result['speed']['value'] - truth['speed']) < 15
        assert 50 < np.median(point_errors(result, truth)) < 120


@pytest.fixture(scope='module')
def realistic():
    """ The defaults: 0.2 px stars, 0.3 px meteor, stored plates a little off, sigma from the fit. """
    rows = []
    for seed in range(REALISTIC_SEEDS):
        job, truth = through_plates(seed=seed)
        result = solve(job)
        ra, dec = radiant_radec(truth)
        radiant = result['radiant']
        rows.append({
            'fit': [observer['plate']['residual_rms'] for observer in truth['observers']],
            'meteor': [observer['plate']['meteor_rms'] for observer in truth['observers']],
            'speed_error': result['speed']['value'] - truth['speed'],
            'speed_pull': (result['speed']['value'] - truth['speed']) / result['speed']['sigma'],
            'ra_pull': ((radiant['right_ascension'] - ra + 180) % 360 - 180) / radiant['sigma_right_ascension'],
            'dec_pull': (radiant['declination'] - dec) / radiant['sigma_declination'],
            'radiant_error': radiant_error_arcmin(result, truth),
        })
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


class TestFittedPlates:
    def test_every_plate_fits_to_its_stars_centroid_noise(self, realistic):
        """ 0.2 px at 0.19 degrees a pixel is 0.038 degrees a coordinate """
        assert np.all(realistic['fit'] > 0.03)
        assert np.all(realistic['fit'] < 0.07)

    def test_the_meteor_is_as_good_as_its_own_centroids(self, realistic):
        """ 0.3 px is 0.057 degrees a coordinate, 0.08 on the sky: the plate adds little to it """
        assert 0.06 < np.median(realistic['meteor']) < 0.09

    def test_the_trajectory_comes_back_to_tens_of_metres_per_second_and_arcminutes(self, realistic):
        assert np.median(np.abs(realistic['speed_error'])) < 60
        assert np.median(realistic['radiant_error']) < 15

    def test_the_speed_sigma_is_honest(self, realistic):
        assert abs(np.mean(realistic['speed_pull'])) < 0.6
        assert 0.7 < np.std(realistic['speed_pull'], ddof=1) < 1.45

    def test_the_radiant_sigma_is_a_quarter_too_small(self, realistic):
        """
        One sigma for the whole job, and pixel noise that is neither isotropic on the sky nor the same
        across the sensor: 1.25 over 40 meteors with perfect plates, 1.2-1.5 over 16 with fitted ones.
        Pinned so that a solver that weighs points by their own plate's scale shows here as an improvement.
        """
        spread = np.std(np.concatenate([realistic['ra_pull'], realistic['dec_pull']]), ddof=1)
        assert 0.9 < spread < 1.8

    def test_a_good_plates_own_error_is_small(self):
        """ No meteor noise: what is left is the plates', and it is a fraction of a pixel """
        for seed in range(4):
            job, truth = through_plates(plates_options={'meteor_noise': 0.0}, seed=seed)
            assert max(observer['plate']['meteor_rms'] for observer in truth['observers']) < 0.03
            assert radiant_error_arcmin(solve(job), truth) < 2


class TestStoredPlateFarOut:
    """ AGO's stored plate half a degree out in rotation and a pixel and a quarter in x0 """
    TRUE = plates.DEFAULT_PLATE | {'a0': 40.0}
    OBSERVERS = [AGO | {'plate': TRUE, 'baseline': TRUE | {'a0': 40.5, 'x0': TRUE['x0'] + 0.01}}] + TRUE_CLOCKS[1:]

    def test_the_fit_cannot_reach_it(self):
        _, truth = through_plates(self.OBSERVERS, seed=5, reference='ARBO')
        fits = {observer['id']: observer['plate']['residual_rms'] for observer in truth['observers']}
        assert fits['AGO'] > 1.0
        assert fits['ARBO'] < 0.07 and fits['KNM'] < 0.07

    def test_a_looser_mask_distant_can(self):
        _, truth = through_plates(self.OBSERVERS, {'fit_options': {'mask_distant': 1.0}}, seed=5, reference='ARBO')
        assert truth['observers'][0]['plate']['residual_rms'] < 0.15

    def test_its_sigma_keeps_the_solution_from_following_it(self):
        job, truth = through_plates(self.OBSERVERS, seed=5, reference='ARBO')
        result = solve(job)
        assert abs(result['speed']['value'] - truth['speed']) < 4 * result['speed']['sigma']
        assert radiant_error_arcmin(result, truth) < 30


class TestCentroidLag:
    LAG = 0.02

    def solved(self, lags):
        observers = [observer | {'centroid_lag': lag} for observer, lag in zip(TRUE_CLOCKS, lags, strict=True)]
        job, truth = through_plates(observers, EXACT, seed=5, noise=0.0, magnitude_noise=0.0)
        return solve(job), truth

    def test_alike_at_every_station_it_moves_the_meteor_back_along_its_track(self):
        result, truth = self.solved((self.LAG,) * 3)
        assert abs(result['speed']['value'] - truth['speed']) < 0.01
        assert np.median(point_errors(result, truth)) == pytest.approx(truth['speed'] * self.LAG, rel=1e-3)
        assert all(abs(error) < 1e-5 for error in offset_errors(result, truth).values())

    def test_at_one_station_it_is_that_stations_clock_offset(self):
        """ Its points are put where it saw them, which is where the meteor was the lag earlier """
        result, truth = self.solved((0.0, self.LAG, 0.0))
        assert offset_errors(result, truth)['ARBO'] == pytest.approx(-self.LAG, abs=1e-5)
        errors = point_errors(result, truth)
        arbo = np.concatenate([np.full(len(observer['points']), observer['id'] == 'ARBO')
                               for observer in result['observers']])
        assert np.max(errors[~arbo]) < 1e-6
        assert errors[arbo] == pytest.approx(truth['speed'] * self.LAG, rel=1e-3)
