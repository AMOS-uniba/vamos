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
                (demeteor.physics.atmosphere.us1976_density)

The config is the one vamos meteors have always had (`location`, `velocity` as ITRS x/y/z, `mass`,
`time`, optionally `magnitude` or a `light_curve` of [seconds, absolute magnitude]), plus `model`, which defaults to `linear`, and whatever that model
needs. `location.altitude` is a height above the WGS84 ellipsoid, as EarthLocation takes it.
"""
import abc
import dataclasses

import numpy as np
import scipy as sp
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time
from demeteor.physics.atmosphere import us1976_density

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
        """ How long the meteor shines, in seconds after the epoch: to its light curve's end, if it has one. """
        if self.config.get('light_curve'):
            return float(self.config['light_curve'][-1][0])
        return float(self.config.get('duration', 2.0))


class ShapedLight:
    """
    The light of a model with no physics of its own to give it any: the curve models/meteor.py
    has always drawn, a rise and a fall peaking at 5/8 of the duration, scaled so that its peak is
    the configured absolute magnitude.
    """
    def light(self, seconds) -> np.ndarray:
        curve = self.config.get('light_curve')
        if curve:
            # A measured light curve, as [seconds, absolute magnitude] pairs: interpolated in
            # magnitude, dark before the first and after the last -- a real fireball's brightening
            # and flare, which no smooth shape gives
            times, magnitudes = np.array(curve, dtype=float).T
            seconds = np.asarray(seconds, dtype=float)
            power = power_from_magnitude(np.interp(seconds, times, magnitudes))
            return np.where((seconds >= times[0]) & (seconds <= times[-1]), power, 0.0)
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


#: WGS84
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)


def geodetic_height(position) -> np.ndarray:
    """
    Height above the WGS84 ellipsoid of ITRS positions [m], without astropy: an integrator asks for
    it at every step. Bowring's method with two refinements, millimetre-exact at meteor heights.
    """
    position = np.atleast_2d(position)
    x, y, z = position.T
    p = np.hypot(x, y)
    latitude = np.arctan2(z, p * (1 - WGS84_E2))
    for _ in range(3):
        n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(latitude) ** 2)
        height = p / np.cos(latitude) - n
        latitude = np.arctan2(z, p * (1 - WGS84_E2 * n / (n + height)))
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(latitude) ** 2)
    return p / np.cos(latitude) - n


def excitation_coefficient(speed) -> np.ndarray:
    """ Pecina and Ceplecha's excitation coefficient, as asmodeus has it (physics/radiometry.py). """
    v = np.asarray(speed, dtype=float)
    return np.select(
        [v < 6200, v < 20000, v < 60000, v < 100000],
        [0.0,
         (-2.1887e-9 + 4.2903e-13 * v - 1.2447e-17 * v ** 2) * v ** 2,
         2.37044e-6 * v ** 1.25,
         -12.835 + v * (6.7672e-4 + v * (-1.163076e-8 + v * (9.191681e-14 + v * -2.7465805e-19)))],
        1.615 + v * 1.3725e-5,
    )


def luminous_efficiency(speed) -> np.ndarray:
    """ The fraction of the kinetic energy lost with the mass that comes out as light. """
    v = np.asarray(speed, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(v > 1000, 2 * 7.668e6 * excitation_coefficient(v) / v ** 2, 0.0)


class AblationFlight(IntegratedFlight):
    """
    The single-body equations, as asmodeus integrates them (models/meteor.py), in ITRS:

        dv/dt = -Γ A ρa |v| v / (m^1/3 ρm^2/3)  + gravity, Coriolis, centrifugal
        dm/dt = -Λ A ρa |v|^3 m^2/3 / (2 Q ρm^2/3)

    ρa from the 1976 standard atmosphere at the geodetic height. The light is what the lost mass
    carries off, P = -τ (v^2 / 2) dm/dt, τ Pecina and Ceplecha's luminous efficiency unless the
    config pins one. The mass is integrated as its logarithm, which keeps it positive.

    The flight ends when the meteoroid is gone (`end_mass` of what it started with), slows to
    `end_speed`, reaches the ground, or runs out of `duration`, whichever comes first.
    """
    name = 'ablation'

    DEFAULTS = dict(
        density=1000.0,             # meteoroid bulk density [kg m-3]
        shape_factor=1.21,          # A, a sphere
        drag_coefficient=1.0,       # Γ
        heat_transfer=0.5,          # Λ, asmodeus's
        ablation_heat=8e6,          # Q [J kg-1], asmodeus's
        luminous_efficiency=None,   # τ; None for the speed-dependent one
        duration=20.0,              # [s], the longest it is followed
        end_mass=1e-6,              # of the initial
        end_speed=3000.0,           # [m s-1]: luminous flight is over well before this
    )

    def __init__(self, config: dict):
        super().__init__(config)
        self.parameters = self.DEFAULTS | {key: config[key] for key in self.DEFAULTS if key in config}

    def duration(self) -> float:
        return float(self.parameters['duration'])

    def initial_state(self) -> np.ndarray:
        return np.concatenate([self.position0, self.velocity0, [np.log(self.mass0)]])

    def mass_loss(self, position, velocity, log_mass):
        """ dm/dt [kg s-1], negative; rows or a single state. """
        p = self.parameters
        air = us1976_density(geodetic_height(position))
        speed = np.linalg.norm(np.atleast_2d(velocity), axis=-1)
        mass = np.exp(log_mass)
        return -(p['heat_transfer'] * p['shape_factor'] * air * speed ** 3 * mass ** (2 / 3)
                 / (2 * p['ablation_heat'] * p['density'] ** (2 / 3)))

    def derivative(self, t, state):
        p = self.parameters
        position, velocity, log_mass = state[:3], state[3:6], state[6]
        air = float(us1976_density(geodetic_height(position))[0])
        speed = np.linalg.norm(velocity)
        mass = np.exp(log_mass)
        drag = -(p['drag_coefficient'] * p['shape_factor'] * air * speed * velocity
                 / (mass ** (1 / 3) * p['density'] ** (2 / 3)))
        dlogm = float(self.mass_loss(position, velocity, log_mass)[0]) / mass
        return np.concatenate([velocity, drag + rotating_frame_acceleration(position, velocity), [dlogm]])

    def events(self):
        log_end_mass = np.log(self.mass0 * self.parameters['end_mass'])

        def gone(t, state):
            return state[6] - log_end_mass

        def slow(t, state):
            return np.linalg.norm(state[3:6]) - self.parameters['end_speed']

        def ground(t, state):
            return float(geodetic_height(state[:3])[0])

        for event in (gone, slow, ground):
            event.terminal = True
            event.direction = -1
        return [gone, slow, ground]

    def at(self, seconds) -> FlightState:
        seconds, states = self.states(seconds)
        position, velocity, log_mass = states[:, :3], states[:, 3:6], states[:, 6]
        speed = np.linalg.norm(velocity, axis=1)
        efficiency = (luminous_efficiency(speed) if self.parameters['luminous_efficiency'] is None
                      else np.full(speed.shape, float(self.parameters['luminous_efficiency'])))
        power = -efficiency * speed ** 2 / 2 * self.mass_loss(position, velocity, log_mass)
        return FlightState(seconds, position, velocity, np.exp(log_mass), power)


MODELS = {model.name: model for model in (LinearFlight, BallisticFlight, AblationFlight)}


def flight(config: dict) -> Flight:
    """ The model a meteor config names, `linear` if it names none. """
    name = config.get('model', 'linear')
    try:
        return MODELS[name](config)
    except KeyError:
        raise ValueError(f"Unknown flight model {name!r}; known: {', '.join(sorted(MODELS))}") from None
