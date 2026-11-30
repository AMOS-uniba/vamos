"""
How a meteoroid flies, as interchangeable models behind one interface.

A model is built from a meteor config and answers one question: where is it, how fast, how heavy
and how bright at these times. Times are seconds after the config's `time`, positions and
velocities are ITRS (Earth-fixed, rotating) in metres and metres per second, as numpy arrays and
not astropy quantities, because a generator asks for thousands of them and an integrator asks for
them inside its loop.

    linear      constant velocity: a straight line, which is what a trajectory solver assumes first
    ballistic   gravity and the rotating frame (Coriolis, centrifugal), no air
    ablation    the single-body equations: drag and ablation in the 1976 standard atmosphere,
                with gravity and the rotating frame, and the light from the mass it loses

The config is the one vamos meteors have always had (`location`, `velocity` as ITRS x/y/z, `mass`,
`time`, optionally `magnitude`), plus `model`, which defaults to `linear`, and whatever that model
needs. `location.altitude` is a height above the WGS84 ellipsoid, as EarthLocation takes it.
"""
import abc
import dataclasses

import numpy as np
import scipy as sp
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time

#: Earth's gravitational parameter, WGS84 [m3 s-2]
GM = 3.986004418e14
#: Earth's rotation rate (IERS) [rad s-1]. `Meteor.acceleration` has 7.2921550e-5, a digit off.
OMEGA = np.array([0.0, 0.0, 7.292115e-5])

#: Radiated power of a zero-magnitude meteor at 100 km [W], as in models/meteor.py
POWER_AT_ZERO = 1500.0


def magnitude_from_power(power):
    """ Absolute (100 km) magnitude of a radiated power in watts; +inf for none. """
    power = np.asarray(power, dtype=float)
    with np.errstate(divide='ignore'):
        return -2.5 * np.log10(power / POWER_AT_ZERO)


def power_from_magnitude(magnitude):
    return POWER_AT_ZERO * 10 ** (-0.4 * np.asarray(magnitude, dtype=float))


@dataclasses.dataclass
class FlightState:
    """ The state at each requested time. Arrays of N rows. """
    seconds: np.ndarray         # (N,) after the config's time
    position: np.ndarray        # (N, 3) ITRS [m]
    velocity: np.ndarray        # (N, 3) ITRS [m/s]
    mass: np.ndarray            # (N,) [kg]
    power: np.ndarray           # (N,) radiated [W]

    @property
    def magnitude(self) -> np.ndarray:
        return magnitude_from_power(self.power)

    def geodetic(self) -> EarthLocation:
        return EarthLocation.from_geocentric(*self.position.T, unit=u.m)


class Flight(abc.ABC):
    name: str = None

    def __init__(self, config: dict):
        self.config = config
        self.epoch = Time(config['time'], scale='utc')
        location = config['location']
        start = EarthLocation.from_geodetic(location['longitude'] * u.deg, location['latitude'] * u.deg,
                                            location['altitude'] * u.m)
        self.position0 = np.array([start.x.to_value(u.m), start.y.to_value(u.m), start.z.to_value(u.m)])
        velocity = config['velocity']
        self.velocity0 = np.array([float(velocity['x']), float(velocity['y']), float(velocity['z'])])
        self.mass0 = float(config.get('mass', 1.0))

    @abc.abstractmethod
    def at(self, seconds) -> FlightState:
        """ The state at these seconds after the epoch. """

    def duration(self) -> float:
        """ How long the meteor shines, in seconds after the epoch. """
        return float(self.config.get('duration', 2.0))


class ShapedLight:
    """
    The light of a model with no physics of its own to give it any: the curve models/meteor.py
    has always drawn, a rise and a fall peaking at 5/8 of the duration, scaled so that its peak is
    the configured absolute magnitude.
    """
    def light(self, seconds) -> np.ndarray:
        tau = np.clip(np.asarray(seconds, dtype=float) / self.duration(), 0.0, 1.0)
        shape = (1 - tau) ** 3 * tau ** 5
        peak = (3 / 8) ** 3 * (5 / 8) ** 5
        return power_from_magnitude(self.config.get('magnitude', -2.0)) * shape / peak


class LinearFlight(ShapedLight, Flight):
    name = 'linear'

    def at(self, seconds) -> FlightState:
        seconds = np.atleast_1d(np.asarray(seconds, dtype=float))
        position = self.position0 + np.outer(seconds, self.velocity0)
        velocity = np.broadcast_to(self.velocity0, position.shape).copy()
        mass = np.full(seconds.shape, self.mass0)
        return FlightState(seconds, position, velocity, mass, self.light(seconds))


def rotating_frame_acceleration(position, velocity):
    """ Gravity of a point Earth, Coriolis and centrifugal, in ITRS. Rows or one vector. """
    r = np.linalg.norm(position, axis=-1, keepdims=True)
    return (-GM * position / r ** 3
            - 2 * np.cross(OMEGA, velocity)
            - np.cross(OMEGA, np.cross(OMEGA, position)))


class IntegratedFlight(Flight):
    """
    A model whose state comes out of an integrator: integrated once, densely, over its whole
    flight, and then read at whatever times are asked for.
    """
    #: Relative and absolute tolerances. Absolute in metres and m/s: a millimetre is plenty.
    RTOL, ATOL = 1e-10, 1e-3

    def __init__(self, config: dict):
        super().__init__(config)
        self._solution = None

    @abc.abstractmethod
    def derivative(self, t, state) -> np.ndarray:
        """ d(state)/dt, the state being position (3), velocity (3) and whatever the model adds. """

    def initial_state(self) -> np.ndarray:
        return np.concatenate([self.position0, self.velocity0])

    def events(self) -> list:
        return []

    def solution(self):
        if self._solution is None:
            self._solution = sp.integrate.solve_ivp(
                self.derivative, (0.0, self.duration()), self.initial_state(), method='DOP853',
                dense_output=True, rtol=self.RTOL, atol=self.ATOL, events=self.events() or None)
            if self._solution.status == -1:
                raise RuntimeError(f"Integration of a {self.name} flight failed: {self._solution.message}")
        return self._solution

    def end(self) -> float:
        """ When the flight actually ended: the duration, or earlier if an event stopped it. """
        return float(self.solution().t[-1])

    def states(self, seconds):
        seconds = np.atleast_1d(np.asarray(seconds, dtype=float))
        if np.any(seconds < 0) or np.any(seconds > self.end() + 1e-9):
            raise ValueError(f"A {self.name} flight covers 0 to {self.end():.3f} s, not {seconds.min():.3f} to {seconds.max():.3f}")
        return seconds, self.solution().sol(seconds).T


class BallisticFlight(ShapedLight, IntegratedFlight):
    name = 'ballistic'

    def derivative(self, t, state):
        position, velocity = state[:3], state[3:6]
        return np.concatenate([velocity, rotating_frame_acceleration(position, velocity)])

    def at(self, seconds) -> FlightState:
        seconds, states = self.states(seconds)
        mass = np.full(seconds.shape, self.mass0)
        return FlightState(seconds, states[:, :3], states[:, 3:6], mass, self.light(seconds))


MODELS = {model.name: model for model in (LinearFlight, BallisticFlight)}


def flight(config: dict) -> Flight:
    """ The model a meteor config names, `linear` if it names none. """
    name = config.get('model', 'linear')
    try:
        return MODELS[name](config)
    except KeyError:
        raise ValueError(f"Unknown flight model {name!r}; known: {', '.join(sorted(MODELS))}") from None
