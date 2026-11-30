#!/usr/bin/env python
"""
Generate a trajectory-solving job, and the truth it was made from.

A meteor (configs/meteors/*.yaml, with a `model`: see models/flight.py) is flown once and observed
from several sites (configs/observers/*.yaml). Each observer samples it on its own frame grid --
its own frame rate, its own phase -- and reports what a camera with a fitted plate would: the time,
and the altitude and azimuth with Gaussian noise. Then the camera's failings are added: frames
dropped at random, and a clock that is off by a constant.

Two documents come out:

    amos-trajectory-job/1       what a solver gets: per observer, a WGS84 position and the points
    vamos-trajectory-truth/1    what it should find: the model, the line, the speed, every clock's
                                offset, and each reported point's true time and position

With `astrometry: plate` the altitudes and azimuths are not the truth plus noise but what a camera
would measure: centroids on its sensor, reduced through a plate that demeteor.fitting has refined
against the stars in the same frame (plates.py). The truth then records each observer's plates.

A reported time is the true time minus the observer's offset, plus `clock_rate` times the seconds
since the epoch, plus a timestamp error of its own of 1σ `jitter`. With neither of the last two, a
solver that fits an offset per observer should land on `clock_offset` -- relative to whichever
observer it holds fixed, since nothing in the data says which clock is right. Each truth point's
`time` is when the meteor really was there, so a solver's corrected times can be checked against it.

`altitude` in an observer config is a height above the WGS84 ellipsoid, as EarthLocation takes it,
and goes into the job as `height`. The AMOS server's own altitudes are orthometric; it converts.
"""
import argparse
import datetime
import sys

import numpy as np
import yaml
from astropy import units as u
from astropy.coordinates import ITRS, AltAz, CartesianRepresentation, EarthLocation
from astropy.time import Time

import plates
from models.flight import flight as make_flight

JOB_FORMAT = 'amos-trajectory-job/1'
TRUTH_FORMAT = 'vamos-trajectory-truth/1'

DEFAULTS = dict(
    fps=25.0,               # frames per second, per observer unless given per observer
    noise=0.02,             # 1σ of the reported altitude and azimuth (on the sky) [deg]
    magnitude_noise=0.1,    # 1σ of the reported apparent magnitude [mag]
    dropout=0.0,            # probability that a frame is lost
    clock_offset=0.0,       # [s], per observer unless given per observer
    clock_rate=0.0,         # fractional rate error: the clock gains this many seconds per second
    jitter=0.0,             # 1σ of each frame's own timestamp error [s]
    min_altitude=5.0,       # below this a camera sees nothing [deg]
    limiting_magnitude=4.0, # fainter than this, apparent, a camera sees nothing
    report_sigma=True,      # whether the job tells the solver the noise it was given
    report_time_sigma=True, # whether it tells it the jitter, which nobody knows for a real station
    astrometry='direct',    # 'direct': the true direction plus `noise`; 'plate': through a fitted plate (plates.py)
    plates=None,            # options for 'plate', over plates.DEFAULTS
)


def iso(time: Time) -> str:
    return time.to_datetime(timezone=datetime.UTC).isoformat(timespec='microseconds')


def location_of(observer: dict) -> EarthLocation:
    location = observer['location']
    return EarthLocation.from_geodetic(location['longitude'] * u.deg, location['latitude'] * u.deg,
                                       location['altitude'] * u.m)


def topocentric(position: np.ndarray, times: Time, location: EarthLocation) -> AltAz:
    """
    Where ITRS positions appear from a location: geometric, no refraction, no aberration.

    Topocentric ITRS, the observer subtracted and named as the frame's location, as astropy
    documents for anything near the Earth and as Observer.observe does through get_itrs(location=).
    Handed a geocentric ITRS position, astropy treats it as an astronomical source and goes the long
    way round through the celestial frames, which put a meteor at 100 km 0.05 degrees out.
    """
    site = np.array([location.x.to_value(u.m), location.y.to_value(u.m), location.z.to_value(u.m)])
    itrs = ITRS(CartesianRepresentation((position - site).T * u.m), obstime=times, location=location)
    return itrs.transform_to(AltAz(obstime=times, location=location))


def observe(meteor, observer: dict, options: dict, rng: np.random.Generator,
            stamps: np.random.Generator) -> tuple[dict, dict]:
    """ One observer's job entry and truth entry. Either may have no points, if it saw nothing. """
    fps = float(observer.get('fps', options['fps']))
    offset = float(observer.get('clock_offset', options['clock_offset']))
    rate = float(observer.get('clock_rate', options['clock_rate']))
    jitter = float(observer.get('jitter', options['jitter']))
    location = location_of(observer)
    end = meteor.end() if hasattr(meteor, 'end') else meteor.duration()

    phase = rng.uniform(0, 1 / fps)
    seconds = np.arange(phase, end, 1 / fps)
    seconds = seconds[rng.uniform(size=seconds.size) >= options['dropout']]
    state = meteor.at(seconds)
    times = meteor.epoch + seconds * u.s
    seen = topocentric(state.position, times, location)

    distance = seen.distance.to_value(u.m)
    apparent = state.magnitude + 5 * np.log10(distance / 100e3)
    visible = (seen.alt.to_value(u.deg) >= options['min_altitude']) & (apparent <= options['limiting_magnitude'])

    sigma = float(options['noise'])
    altitude = seen.alt.to_value(u.deg)[visible]
    azimuth = seen.az.to_value(u.deg)[visible]
    noisy_altitude = altitude + rng.normal(0, sigma, altitude.size)
    # Noise on the sky, not in azimuth: a degree of azimuth near the zenith is no distance at all
    noisy_azimuth = (azimuth + rng.normal(0, sigma, azimuth.size) / np.cos(np.radians(altitude))) % 360
    noisy_magnitude = apparent[visible] + rng.normal(0, options['magnitude_noise'], altitude.size)
    # The clock: behind by `offset`, gaining `rate` seconds a second from the meteor's epoch, and
    # every frame stamped with an error of its own -- the clock is linear and the stamping is not.
    # Drawn from a generator of its own, so that adding jitter leaves every position as it was.
    elapsed = seconds[visible]
    stamp_errors = stamps.normal(0, jitter, elapsed.size) if jitter > 0 else np.zeros(elapsed.size)
    reported = times[visible] - (offset - rate * elapsed - stamp_errors) * u.s

    name = observer['name']
    # A sigma of zero is no uncertainty at all, which a solver rightly refuses to divide by: noiseless
    # data goes without, and the solver estimates its scatter, which is then the arithmetic's
    point_sigma = {'sigma': sigma} if options['report_sigma'] and sigma > 0 else {}
    timing = {'time_sigma': jitter} if options['report_time_sigma'] and jitter > 0 else {}
    points = [
        {'time': iso(t), 'altitude': float(alt), 'azimuth': float(az), 'magnitude': float(mag)} | point_sigma
        for t, alt, az, mag in zip(reported, noisy_altitude, noisy_azimuth, noisy_magnitude, strict=True)
    ]
    kept = np.arange(altitude.size)
    plate_report = None
    if options['astrometry'] == 'plate':
        points, plate_report = through_plate(meteor, observer, seconds[visible], location, apparent[visible],
                                             [iso(t) for t in reported], options, rng)
        kept = np.array(plate_report.pop('kept'), dtype=int)
    elif options['astrometry'] != 'direct':
        raise ValueError(f"Unknown astrometry {options['astrometry']!r}: 'direct' or 'plate'")
    job = {
        'id': name,
        # As configured, not back out of EarthLocation, which hands them back a few ulps off
        'location': {
            'latitude': float(observer['location']['latitude']),
            'longitude': float(observer['location']['longitude']),
            'height': float(observer['location']['altitude']),
        },
        **timing,
        'points': points,
    }
    true_positions = EarthLocation.from_geocentric(*state.position[visible].T, unit=u.m)
    truth = {
        'id': name,
        'clock_offset': offset,
        'clock_rate': rate,
        'jitter': jitter,
        'fps': fps,
        **({'plate': plate_report} if plate_report is not None else {}),
        'points': [
            {
                'time': iso(t), 'x': float(p[0]), 'y': float(p[1]), 'z': float(p[2]),
                'latitude': float(g.lat.to_value(u.deg)), 'longitude': float(g.lon.to_value(u.deg)),
                'height': float(g.height.to_value(u.m)),
                'altitude': float(alt), 'azimuth': float(az), 'distance': float(d),
                'magnitude': float(m), 'speed': float(np.linalg.norm(v)), 'mass': float(mass),
            }
            for t, p, g, alt, az, d, m, v, mass in zip(times[visible], state.position[visible], true_positions,
                                                        altitude, azimuth, distance[visible], state.magnitude[visible],
                                                        state.velocity[visible], state.mass[visible], strict=True)
        ],
    }
    # A point the plate put off the sensor is not in the job, so it is not in the truth either
    truth['points'] = [truth['points'][index] for index in kept]
    return job, truth


def through_plate(meteor, observer: dict, seconds: np.ndarray, location: EarthLocation, magnitude: np.ndarray,
                  reported: list[str], options: dict, rng: np.random.Generator) -> tuple[list, dict]:
    """
    The visible points measured through a plate fitted to the stars (plates.py), in place of noise.

    Where the meteor apparently was -- refracted, and with the trail's centroid `centroid_lag` behind
    the head -- put on the sensor by the observer's true plate and reduced by the fitted one.
    """
    settings = plates.DEFAULTS | (options['plates'] or {}) | {'report_sigma': options['report_sigma']}
    # Per observer, like the clocks: a longer exposure smears its trail further behind the head
    settings['centroid_lag'] = float(observer.get('centroid_lag', settings['centroid_lag']))
    lagging = seconds - settings['centroid_lag']
    seen = topocentric(meteor.at(lagging).position, meteor.epoch + lagging * u.s, location)
    return plates.measure(observer, plates.refract(seen.alt.to_value(u.deg)), seen.az.to_value(u.deg), magnitude,
                          meteor.epoch + seconds * u.s, reported, meteor.epoch, settings, rng)


def generate(meteor_config: dict, observers: list[dict], options: dict | None = None, *,
             seed: int | None = None) -> tuple[dict, dict]:
    """ The job and its truth. `options` override DEFAULTS; an observer's own keys override both. """
    options = DEFAULTS | (options or {})
    rng = np.random.default_rng(seed)
    stamps = np.random.default_rng(None if seed is None else [seed, 1])
    meteor = make_flight(meteor_config)

    jobs, truths = [], []
    for observer in observers:
        job, truth = observe(meteor, observer, options, rng, stamps)
        if job['points']:
            jobs.append(job)
            truths.append(truth)

    start = meteor.at([0.0])
    speed = float(np.linalg.norm(start.velocity[0]))
    job = {
        'format': JOB_FORMAT,
        'observers': jobs,
        'options': {'model': 'linear'},
    }
    if options['astrometry'] == 'plate':
        # Plates fitted to catalogue stars measure apparent positions, which the solver must unrefract
        job['options']['refraction'] = {key: plates.REFRACTION[key] for key in ('pressure', 'wavelength')}
    truth = {
        'format': TRUTH_FORMAT,
        'seed': seed,
        'options': options,
        'meteor': meteor_config | {'model': meteor.name, 'time': iso(meteor.epoch)},
        'epoch': iso(meteor.epoch),
        'start': {'x': float(start.position[0, 0]), 'y': float(start.position[0, 1]), 'z': float(start.position[0, 2])},
        # Where it comes from, as an ITRS unit vector at the epoch: against the initial velocity
        'radiant': {key: float(value) for key, value in zip('xyz', -start.velocity[0] / speed, strict=True)},
        'speed': speed,
        'observers': truths,
    }
    return job, truth


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a trajectory-solving job and its truth")
    parser.add_argument('meteor', type=argparse.FileType('r'), help="meteor config (config/meteors/*.yaml)")
    parser.add_argument('observers', type=argparse.FileType('r'), nargs='+',
                        help="observer configs (config/observers/*.yaml), two or more")
    parser.add_argument('-o', '--outfile', type=argparse.FileType('w'), default=sys.stdout, help="the job")
    parser.add_argument('-t', '--truth', type=argparse.FileType('w'), help="the truth")
    parser.add_argument('--seed', type=int)
    parser.add_argument('--fps', type=float)
    parser.add_argument('--noise', type=float, help="1σ on the sky [deg]")
    parser.add_argument('--dropout', type=float, help="probability that a frame is lost")
    parser.add_argument('--offsets', type=float, nargs='+', help="clock offset of each observer [s], in order")
    parser.add_argument('--no-sigma', action='store_true', help="do not tell the solver the noise")
    parser.add_argument('--plates', action='store_true',
                        help="measure through plates fitted to the stars (plates.py) instead of adding --noise")
    args = parser.parse_args(argv)

    observers = [yaml.safe_load(file) for file in args.observers]
    if args.offsets is not None:
        if len(args.offsets) != len(observers):
            parser.error(f"{len(args.offsets)} offsets for {len(observers)} observers")
        for observer, offset in zip(observers, args.offsets, strict=True):
            observer['clock_offset'] = offset
    options = {key: value for key, value in (('fps', args.fps), ('noise', args.noise), ('dropout', args.dropout))
               if value is not None}
    if args.no_sigma:
        options['report_sigma'] = False
    if args.plates:
        options['astrometry'] = 'plate'

    job, truth = generate(yaml.safe_load(args.meteor), observers, options, seed=args.seed)
    yaml.safe_dump(job, args.outfile, sort_keys=False)
    if args.truth:
        yaml.safe_dump(truth, args.truth, sort_keys=False)


# Like the other applications here: importing this must not run it
if __name__ == '__main__':
    main()
