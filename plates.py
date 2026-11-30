"""
A meteor measured as a camera measures it: through a plate fitted to the stars in the same frame.

generate.py on its own reports each point's true altitude and azimuth plus Gaussian noise -- the
camera's plate is perfect, and its only failing is scatter. Real plates are not perfect, but they are
not guessed either: each one is refined against the catalogue stars visible in that very frame, and
whatever error it keeps is what a fit to those stars leaves. This module puts that step in, without
rendering a frame:

1. **The true plate.** Each observer has a Borovička plate, its own (`plate:` in its config, the
   twelve in the degrees an amos-reduction/1 carries) or DEFAULT_PLATE turned to its own azimuth.
   The plate the camera has stored, which the fit starts from, is `baseline:` if the config gives
   one, and otherwise the true plate disturbed as in step 4.
2. **The stars.** demeteor's bundled catalogue, apparent (refracted) positions at the meteor's
   epoch, brighter than `star_limit` and above `star_min_altitude`, put on the sensor by the true
   plate. Each centroid gets Gaussian noise of `star_noise` pixels; a fraction `star_dropout` is
   lost, and `spurious` dots that are no star are added, as an aeroplane or a hot pixel would be.
3. **The meteor.** The same: its apparent position, refracted like the stars, on the sensor by the
   true plate, with `meteor_noise` pixels of noise. Its centroid can lag the head by `centroid_lag`
   seconds -- a trail smeared over the exposure is measured behind where the meteoroid is, which a
   solver sees as a clock offset or a deceleration rather than as a position error.
4. **The fit.** The true plate disturbed by `baseline_rotation` degrees in a0, `baseline_shift`
   pixels in x0 and y0 and a fraction `baseline_scale` in V is the starting plate, as a camera's
   stored plate is a little off by the night it is used. demeteor.fitting refines it against the
   star dots -- the same code the AMOS server runs -- and reduces the meteor's dots through it.
5. **The job.** The reduced altitudes and azimuths go into the trajectory job, with the fit's
   residual RMS as each point's sigma (as the server sends it) and the refraction the catalogue
   applies, for the solver to remove.

What it leaves out: the video, the detector (Kvant) that finds the dots, vignetting, saturation and
the point spread function. The dots are centroids from the start, and their noise is a number.

Sensor coordinates are millimetres, as demeteor.fitting takes them; noise is given in pixels of
`pixel` millimetres. DEFAULT_PLATE puts the horizon about 3.9 mm from the centre, so the default
8 µm pixel makes an all-sky image about 980 pixels across, as an AMOS camera's is.
"""
import copy
import datetime
import math

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time
from demeteor.catalogue import Catalogue
from demeteor.fitting import fit
from demeteor.fitting.driver import plate_from_degrees
from demeteor.trajectory.documents import Refraction

#: A plausible all-sky plate, in the degrees an amos-reduction/1 carries: demeteor's own fitting
#: tests use it. `a0` is the azimuth the sensor's x axis is turned to, and is given per observer.
DEFAULT_PLATE = dict(x0=0.05, y0=-0.03, a0=100.0, a=1e-4, f=65.0,
                     v=0.42, s=-0.08, d=0.13, p=0.0, q=0.0, epsilon=1.5, e=210.0)

#: What the catalogue's apparent positions are refracted by (Catalogue.altaz: 1000 hPa, 550 nm, and
#: astropy's defaults of 0 °C and dry air), and so what the solver must take out again
REFRACTION = dict(pressure=1000.0, temperature=0.0, humidity=0.0, wavelength=0.55)

DEFAULTS = dict(
    pixel=0.008,                # [mm]
    sensor_radius=4.0,          # dots further from the centre are off the sensor [mm]
    star_limit=4.0,             # faintest star a frame shows [mag]
    star_min_altitude=10.0,     # lower than this the roof, the trees and the haze [deg]
    star_noise=0.2,             # 1σ of a star's centroid, in each coordinate [px]
    star_dropout=0.0,           # fraction of stars not found
    spurious=0,                 # dots that are no star
    meteor_noise=0.3,           # 1σ of a meteor centroid, in each coordinate [px]
    centroid_lag=0.0,           # how far behind the head the trail's centroid is [s]
    baseline_rotation=0.1,      # 1σ of the starting plate's error in a0 [deg]
    baseline_shift=0.5,         # 1σ of its error in x0 and y0 [px]
    baseline_scale=0.001,       # 1σ of its fractional error in V
    fit_options=None,           # passed to demeteor.fitting as the job's options
)


def refract(altitude):
    """
    Apparent altitude [deg] of geometric ones, refracted as the catalogue's stars are.

    The inverse of demeteor.trajectory's Refraction.geometric -- ERFA's refco and the formula its
    atoiq applies -- by fixed-point iteration, so that the solver's unrefraction undoes it exactly.
    ERFA's own forward step (atioq, what astropy's AltAz applies to the stars) agrees with it to
    well under a milliarcsecond above the 10 degrees anything is measured at here.
    """
    air = Refraction(**REFRACTION)
    geometric = np.asarray(altitude, dtype=float)
    apparent = geometric.copy()
    for _ in range(8):
        apparent = apparent + (geometric - air.geometric(apparent))
    return apparent


def true_plate(observer: dict, rng: np.random.Generator) -> dict:
    """ The observer's own plate, or the default one turned to a random azimuth. """
    if 'plate' in observer:
        return {key: float(value) for key, value in observer['plate'].items()}
    return DEFAULT_PLATE | {'a0': float(rng.uniform(0, 360))}


def baseline(plate: dict, options: dict, rng: np.random.Generator) -> dict:
    """ The plate as the camera has it stored: a little off. """
    shift = options['baseline_shift'] * options['pixel']
    return plate | {
        'a0': plate['a0'] + rng.normal(0, options['baseline_rotation']),
        'x0': plate['x0'] + rng.normal(0, shift),
        'y0': plate['y0'] + rng.normal(0, shift),
        'v': plate['v'] * (1 + rng.normal(0, options['baseline_scale'])),
    }


def on_sensor(plate, altitude, azimuth):
    """ Degrees on the sky to millimetres on the sensor, by inverting the plate. """
    return plate.invert(np.pi / 2 - np.radians(altitude), np.radians(azimuth))


def flux(magnitude):
    """ An intensity the fit's photometry can calibrate: any scale, as long as it is the stars' too. """
    return 10 ** (-0.4 * (np.asarray(magnitude, dtype=float) - 10.0))


def star_dots(plate, location: EarthLocation, time: Time, options: dict, rng: np.random.Generator) -> list:
    catalogue = Catalogue.bundled()
    altaz = catalogue.altaz(location, time, masked=False)
    vmag = catalogue.vmag(location, time, masked=False)
    altitude = altaz.alt.degree
    chosen = (altitude > options['star_min_altitude']) & (vmag < options['star_limit'])
    chosen &= rng.uniform(size=chosen.size) >= options['star_dropout']

    x, y = on_sensor(plate, altitude[chosen], altaz.az.degree[chosen])
    sigma = options['star_noise'] * options['pixel']
    x = x + rng.normal(0, sigma, x.size)
    y = y + rng.normal(0, sigma, y.size)
    intensity = flux(vmag[chosen])
    inside = np.isfinite(x) & np.isfinite(y) & (np.hypot(x, y) < options['sensor_radius'])
    dots = [{'x': float(a), 'y': float(b), 'intensity': float(i)}
            for a, b, i in zip(x[inside], y[inside], intensity[inside], strict=True)]

    # Uniform over the disc, and as bright as a middling star, so the fit cannot tell them by that
    for _ in range(int(options['spurious'])):
        radius = options['sensor_radius'] * math.sqrt(rng.uniform())
        angle = rng.uniform(0, 2 * math.pi)
        dots.append({'x': radius * math.cos(angle), 'y': radius * math.sin(angle),
                     'intensity': float(flux(3.0))})
    return dots


def measure(observer: dict, apparent_altitude, apparent_azimuth, apparent_magnitude, times: Time,
            reported: list[str], epoch: Time, options: dict, rng: np.random.Generator) -> tuple[list, dict]:
    """
    One observer's meteor, reduced through a plate fitted to its stars.

    Returns the job's points (time, altitude, azimuth, magnitude and sigma) and what went into them,
    for the truth: the three plates, how many stars the fit kept, its residual, and how far the
    reduced meteor is from where it apparently was -- the plate's own error, separated from the rest.
    """
    options = DEFAULTS | options
    truth = true_plate(observer, rng)
    # The camera's stored plate, if the observer names one; else the true one, a little off
    start = ({key: float(value) for key, value in observer['baseline'].items()} if 'baseline' in observer
             else baseline(truth, options, rng))
    plate = plate_from_degrees(truth)
    location = observer['location']
    earth = EarthLocation.from_geodetic(location['longitude'] * u.deg, location['latitude'] * u.deg,
                                        location['altitude'] * u.m)

    stars = star_dots(plate, earth, epoch, options, rng)
    x, y = on_sensor(plate, apparent_altitude, apparent_azimuth)
    sigma = options['meteor_noise'] * options['pixel']
    x = x + rng.normal(0, sigma, x.size)
    y = y + rng.normal(0, sigma, y.size)
    on = np.isfinite(x) & np.isfinite(y) & (np.hypot(x, y) < options['sensor_radius'])
    meteor = [{'fno': int(number), 'x': float(a), 'y': float(b), 'intensity': float(i), 'time': stamp}
              for number, (a, b, i, stamp, keep)
              in enumerate(zip(x, y, flux(apparent_magnitude), reported, on, strict=True)) if keep]

    job = {
        'format': 'amos-fit-job/1',
        'identification': f"vamos-{observer['name']}",
        'station': observer['name'],
        'timestamp': epoch.to_datetime(timezone=datetime.UTC).isoformat(),
        'location': {'latitude': location['latitude'], 'longitude': location['longitude'],
                     'altitude': location['altitude']},
        'baseline': start,
        'baseline_code': 'vamos',
        'stars': stars,
        'meteor': meteor,
        'options': copy.deepcopy(options['fit_options'] or {}),
    }
    reduction = fit(job)['reductions'][0]
    rms = reduction['fit']['residual_rms']

    found = {point['fno']: point for point in reduction['meteor']}
    points, errors = [], []
    for number in sorted(found):
        point = found[number]
        points.append({
            'time': point['time'], 'altitude': point['alt'], 'azimuth': point['az'],
            **({'magnitude': point['magnitude']} if point['magnitude'] is not None else {}),
            **({'sigma': rms} if options.get('report_sigma', True) and rms else {}),
        })
        errors.append(separation(point['alt'], point['az'], apparent_altitude[number], apparent_azimuth[number]))

    report = {
        'true': truth,
        'baseline': start,
        'fitted': reduction['projection'],
        'stars': len(stars),
        'stars_fitted': reduction['fit']['stars'],
        'residual_rms': rms,
        # The reduced meteor against where it apparently was: what the plate got wrong, alone [deg]
        'meteor_rms': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        'meteor_points': len(points),
        'kept': sorted(found),
    }
    return points, report


def separation(alt1, az1, alt2, az2) -> float:
    """ Degrees between two directions on the sky, by atan2: acos loses everything below 1e-8 """
    def unit(alt, az):
        alt, az = math.radians(alt), math.radians(az)
        return np.array([math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt)])
    a, b = unit(alt1, az1), unit(alt2, az2)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), a @ b))
