"""
Everything on a meteor camera's video that is not a meteor and not a star, so a detector has to be
told apart from it -- with its truth.

A detector that only ever sees meteors learns nothing about what to reject, so these are rendered the
way the meteor is: through the same Scene, the same point spread, the same smear over the exposure and
the same noise. Five kinds, each a class here and named in a film's `objects` by `kind`:

    satellite       a straight, steady crawl along a great circle, at a constant angular rate, now and
                    then a glint (`flare`), and perhaps vanishing into the Earth's shadow (`shadow`)
    aeroplane       a slower or similar crawl that may turn, and lights that **blink**: wing strobes,
                    a beacon, steady navigation lights, a fraction of a degree apart
    reflection      a light fixed in altitude and azimuth -- a glint off a mast, a lamp on a hill --
                    which a star is not, and which may flicker
    hot_pixel       one pixel too bright in every frame: no point spread, no motion
    spike           an ion or cosmic-ray event: a pixel or two, in one frame only

The first three are light arriving through the lens and go into the Scene as SkyPointSources. They are
smeared over the exposure as the meteor is, but leave **no wake**: nothing glows behind an aeroplane.
The last two happen in the camera and are added to the readout in counts, after the noise, with no
point spread -- which is precisely what tells them from a faint star.

**Units.** Positions are apparent altitude and azimuth in degrees -- what the camera sees, refraction
included -- and times are seconds from the film's epoch. Magnitudes are above the atmosphere, as a
star's are: the Scene dims everything by its air mass, a reflection near the horizon too. Motion is
in degrees per second along the sky, `heading` the direction of it measured from straight up (towards
the zenith) through increasing azimuth: 90 is along the horizon towards larger azimuth.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from astropy import units as u

from effects import brightness
from models.skypointsource import SkyPointSource


def unit(altitude, azimuth) -> np.ndarray:
    """ Degrees to a unit vector: east, north, up """
    alt, az = np.radians(altitude), np.radians(azimuth)
    return np.array([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])


def angles(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ A unit vector (or an array of them along the last axis) to altitude and azimuth, degrees """
    east, north, up = vector[..., 0], vector[..., 1], vector[..., 2]
    return np.degrees(np.arcsin(np.clip(up, -1, 1))), np.degrees(np.arctan2(east, north)) % 360


def tangent(position: np.ndarray, heading: float) -> np.ndarray:
    """ The direction on the sky at `position` that `heading` names: 0 up, 90 towards larger azimuth """
    alt, az = (math.radians(a) for a in angles(position))
    up = np.array([-math.sin(alt) * math.sin(az), -math.sin(alt) * math.cos(az), math.cos(alt)])
    along = np.array([math.cos(az), -math.sin(az), 0.0])
    return math.cos(math.radians(heading)) * up + math.sin(math.radians(heading)) * along


def rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """ Rodrigues: `vector` turned by `angle` radians about the unit `axis` """
    return (vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle)
            + axis * np.dot(axis, vector) * (1 - math.cos(angle)))


def path(altitude, azimuth, heading, rate, turn, times) -> tuple[np.ndarray, np.ndarray]:
    """
    Unit vectors of an object moving at `rate` deg/s from (altitude, azimuth) at time 0, setting off
    along `heading`, its heading turning at `turn` deg/s; and its direction of motion at each time.

    Stepped, not closed-form, because a turning object has none worth writing: at a millisecond a
    step the error is far below a pixel. Times before zero are reached by stepping backwards.
    """
    times = np.asarray(times, dtype=float)
    positions = np.empty((times.size, 3))
    directions = np.empty((times.size, 3))
    start = unit(altitude, azimuth)
    forward = tangent(start, heading)
    order = np.argsort(times)
    for sign in (1, -1):
        here, going, now = start.copy(), forward.copy(), 0.0
        chosen = order if sign > 0 else order[::-1]
        for index in chosen:
            t = times[index]
            if (t < 0) if sign > 0 else (t >= 0):
                continue
            while (now < t) if sign > 0 else (now > t):
                step = min(abs(t - now), 0.01) * sign
                axis = np.cross(here, going)
                axis /= np.linalg.norm(axis)
                angle = math.radians(rate * step)
                here, going = rotate(here, axis, angle), rotate(going, axis, angle)
                if turn:
                    going = rotate(going, here, -math.radians(turn * step))
                now += step
            positions[index], directions[index] = here, going
    return positions, directions


def offset(position: np.ndarray, direction: np.ndarray, along: float, across: float) -> np.ndarray:
    """ A point `along` degrees ahead and `across` degrees to the right of `position` """
    right = np.cross(direction, position)
    moved = position + math.radians(along) * direction + math.radians(across) * right
    return moved / np.linalg.norm(moved, axis=-1, keepdims=True)


def blink(times, period, flash, phase) -> np.ndarray:
    """ 1 while a light with this period [s] is on for `flash` seconds from `phase` of it, else 0 """
    if not period:
        return np.ones_like(times, dtype=float)
    return (((np.asarray(times) / period - phase) % 1.0) < flash / period).astype(float)


class Light:
    """ Something on the video. `kind` names the class; subclasses say how it is drawn. """
    kind = None
    in_sky = True

    @classmethod
    def from_dict(cls, config: dict) -> Light:
        config = dict(config)
        kind = config.pop('kind')
        return KINDS[kind](**config)


@dataclass
class SkyLight(Light):
    """ Light that comes through the lens: a list of points, each a position and a flux over time """
    distance: float = 1e5       # [m] only to fill SkyPointSource's column; nothing here depends on it

    def points(self, times) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """ (altitude, azimuth, flux [W/m2]) of each of its lights at `times` """
        raise NotImplementedError

    def sources(self, epoch, times) -> list[SkyPointSource]:
        when = epoch + np.asarray(times) * u.s
        return [SkyPointSource(alt * u.deg, az * u.deg, np.full(alt.size, self.distance) * u.m,
                               flux * u.W / u.m ** 2, when)
                for alt, az, flux in self.points(times)]


@dataclass
class Satellite(SkyLight):
    kind = 'satellite'
    altitude: float = 45.0
    azimuth: float = 0.0
    heading: float = 90.0
    rate: float = 0.7           # [deg/s] a low orbit near the zenith is around a degree a second
    magnitude: float = 4.0
    flare: dict | None = None   # {time [s], magnitude at its peak, width [s], one sigma}
    shadow: dict | None = None  # {time [s] it begins to fade, fade [s] to nothing}
    distance: float = 8e5

    def points(self, times):
        times = np.asarray(times, dtype=float)
        positions, _ = path(self.altitude, self.azimuth, self.heading, self.rate, 0.0, times)
        flux = np.full(times.size, brightness.flux_from_magnitude(self.magnitude))
        if self.flare:
            extra = brightness.flux_from_magnitude(self.flare['magnitude']) - flux
            flux = flux + np.clip(extra, 0, None) * np.exp(
                -0.5 * ((times - self.flare['time']) / self.flare.get('width', 0.3)) ** 2)
        if self.shadow:
            fade = max(float(self.shadow.get('fade', 0.5)), 1e-6)
            flux = flux * np.clip(1 - (times - self.shadow['time']) / fade, 0, 1)
        alt, az = angles(positions)
        return [(alt, az, flux)]


def default_aeroplane_lights(span: float) -> list[dict]:
    """
    What an airliner shows at night, to a camera that cannot see colour: white strobes on both
    wingtips flashing together about once a second, a beacon on the fuselage a little slower, and
    the steady navigation lights at the wingtips. `span` is the wingspan in degrees: 35 m at 10 km is
    0.2, which is two pixels on an AMOS all-sky camera -- so the lights blur into one, and the blinking
    is what is left to see.
    """
    half = span / 2
    return [
        {'along': 0.0, 'across': -half, 'magnitude': 0.5, 'period': 1.0, 'flash': 0.05, 'phase': 0.0},
        {'along': 0.0, 'across': half, 'magnitude': 0.5, 'period': 1.0, 'flash': 0.05, 'phase': 0.0},
        {'along': 0.0, 'across': 0.0, 'magnitude': 2.0, 'period': 1.3, 'flash': 0.1, 'phase': 0.4},
        {'along': 0.0, 'across': -half, 'magnitude': 3.5},
        {'along': 0.0, 'across': half, 'magnitude': 3.5},
    ]


@dataclass
class Aeroplane(SkyLight):
    kind = 'aeroplane'
    altitude: float = 30.0
    azimuth: float = 0.0
    heading: float = 90.0
    rate: float = 0.5           # [deg/s] 250 m/s at 20 km is 0.7
    turn: float = 0.0           # [deg/s] how fast the heading changes; an airliner's standard turn is 3
    span: float = 0.2           # [deg]
    lights: list = field(default_factory=list)
    distance: float = 2e4

    def __post_init__(self):
        if not self.lights:
            self.lights = default_aeroplane_lights(self.span)

    def points(self, times):
        times = np.asarray(times, dtype=float)
        positions, directions = path(self.altitude, self.azimuth, self.heading, self.rate, self.turn, times)
        drawn = []
        for light in self.lights:
            where = offset(positions, directions, light.get('along', 0.0), light.get('across', 0.0))
            alt, az = angles(where)
            on = blink(times, light.get('period'), light.get('flash', 0.05), light.get('phase', 0.0))
            drawn.append((alt, az, on * brightness.flux_from_magnitude(light['magnitude'])))
        return drawn


@dataclass
class Reflection(SkyLight):
    kind = 'reflection'
    altitude: float = 3.0
    azimuth: float = 0.0
    magnitude: float = 3.0
    flicker: float = 0.0        # the relative depth of a sinusoidal flicker, 0 to 1
    frequency: float = 0.0      # [Hz] mains at 100 Hz seen at 20 fps aliases to whatever it drifts to
    phase: float = 0.0          # [cycles]
    distance: float = 1e3

    def points(self, times):
        times = np.asarray(times, dtype=float)
        flux = brightness.flux_from_magnitude(self.magnitude) * (
            1 + self.flicker * np.sin(2 * np.pi * (self.frequency * times + self.phase)))
        return [(np.full(times.size, self.altitude), np.full(times.size, self.azimuth), np.clip(flux, 0, None))]


@dataclass
class CameraLight(Light):
    """ Made in the camera, not the sky: counts added to the readout, in truth pixels """
    in_sky = False

    def events(self, frames: int, width: int, height: int, rng: np.random.Generator) -> list[dict]:
        """ What is added: {frame, x, y, counts}, x and y a pixel's centre in truth convention """
        raise NotImplementedError


@dataclass
class HotPixel(CameraLight):
    kind = 'hot_pixel'
    x: float = 0.5
    y: float = 0.5
    counts: float = 60.0        # above whatever the pixel would read anyway
    noise: float = 5.0          # [counts rms] frame to frame

    def events(self, frames, width, height, rng):
        x, y = math.floor(self.x) + 0.5, math.floor(self.y) + 0.5
        return [{'frame': index, 'x': x, 'y': y, 'counts': float(max(self.counts + rng.normal(0, self.noise), 0))}
                for index in range(frames)]


@dataclass
class Spike(CameraLight):
    """ `rate` events a frame on average, anywhere, each a pixel or a pair, in one frame only """
    kind = 'spike'
    rate: float = 0.2
    counts: tuple = (40.0, 250.0)   # drawn uniformly between

    def events(self, frames, width, height, rng):
        drawn = []
        for index in range(frames):
            for _ in range(rng.poisson(self.rate)):
                x, y = int(rng.integers(0, width)) + 0.5, int(rng.integers(0, height)) + 0.5
                drawn.append({'frame': index, 'x': x, 'y': y, 'counts': float(rng.uniform(*self.counts))})
                if rng.random() < 0.3:
                    dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(rng.integers(0, 4))]
                    if 0 <= x + dx < width and 0 <= y + dy < height:
                        drawn.append({'frame': index, 'x': x + dx, 'y': y + dy,
                                      'counts': float(rng.uniform(*self.counts)) / 2, 'part': True})
        return drawn


KINDS = {cls.kind: cls for cls in (Satellite, Aeroplane, Reflection, HotPixel, Spike)}


def deposit(readout: np.ndarray, events: list[dict], saturation: int) -> np.ndarray:
    """
    Camera events added to a frame in Scene's orientation (row 0 at the bottom, as truth y is), clipped
    where the camera clips. A pixel can be hit twice and the counts add.
    """
    out = readout.astype(float)
    for event in events:
        out[int(event['y']), int(event['x'])] += event['counts']
    return np.clip(out, 0, saturation)


def population(rng: np.random.Generator, counts: dict, *, width: int, height: int, duration: float) -> list[dict]:
    """
    Objects drawn at random, `counts` of each kind, for a training set. Times are spread over
    `duration` seconds. The ranges are generous on purpose: a classifier should meet the edges of
    each class, where they overlap, not only the middle.
    """
    drawn = []
    for kind, count in counts.items():
        for _ in range(int(count)):
            if kind == 'satellite':
                config = dict(altitude=rng.uniform(20, 80), azimuth=rng.uniform(0, 360),
                              heading=rng.uniform(0, 360), rate=rng.uniform(0.2, 1.5),
                              magnitude=rng.uniform(1.5, 6.0))
                if rng.random() < 0.15:
                    config['flare'] = dict(time=rng.uniform(0, duration), magnitude=config['magnitude'] - rng.uniform(1, 5),
                                           width=rng.uniform(0.1, 0.8))
                if rng.random() < 0.1:
                    config['shadow'] = dict(time=rng.uniform(0, duration), fade=rng.uniform(0.3, 2.0))
            elif kind == 'aeroplane':
                config = dict(altitude=rng.uniform(8, 60), azimuth=rng.uniform(0, 360),
                              heading=rng.uniform(0, 360), rate=rng.uniform(0.1, 1.0),
                              turn=rng.uniform(-3, 3) if rng.random() < 0.3 else 0.0,
                              span=rng.uniform(0.05, 0.4))
                lights = default_aeroplane_lights(config['span'])
                strobe, beacon = rng.uniform(0.85, 1.3), rng.uniform(0.9, 1.6)
                phase, bright = rng.uniform(0, 1), rng.uniform(-1.5, 2.5)
                for light in lights:
                    if light.get('period') == 1.0:
                        light.update(period=strobe, phase=phase, magnitude=bright)
                    elif light.get('period'):
                        light.update(period=beacon, phase=rng.uniform(0, 1), magnitude=bright + rng.uniform(0.5, 2.5))
                    else:
                        light['magnitude'] = bright + rng.uniform(2, 4)
                config['lights'] = lights
            elif kind == 'reflection':
                config = dict(altitude=rng.uniform(0.5, 12), azimuth=rng.uniform(0, 360),
                              magnitude=rng.uniform(1.0, 6.0))
                if rng.random() < 0.5:
                    config.update(flicker=rng.uniform(0.05, 0.8), frequency=rng.uniform(0.05, 4.0),
                                  phase=rng.uniform(0, 1))
            elif kind == 'hot_pixel':
                config = dict(x=float(rng.integers(0, width)) + 0.5, y=float(rng.integers(0, height)) + 0.5,
                              counts=rng.uniform(15, 150), noise=rng.uniform(1, 10))
            elif kind == 'spike':
                config = dict(rate=rng.uniform(0.05, 0.5))
            else:
                raise ValueError(f"No such kind of object: {kind!r}; there are {', '.join(KINDS)}")
            drawn.append({'kind': kind, **{key: _plain(value) for key, value in config.items()}})
    return drawn


def _plain(value):
    """ numpy scalars to Python's, so that a config drawn here dumps as YAML and reads back """
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value
