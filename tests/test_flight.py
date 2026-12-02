"""
The flight models (models/flight.py): `linear` is what vamos always flew, `ballistic` adds gravity
and the rotating frame, `ablation` adds the air, and all are read back at arbitrary times.
"""
import numpy as np
import pytest
from astropy import units as u

from models.flight import (
    GM,
    OMEGA,
    AblationFlight,
    BallisticFlight,
    LinearFlight,
    flight,
    geodetic_height,
    luminous_efficiency,
    rotating_frame_acceleration,
)
from models.meteor import Meteor

CONFIG = {
    'location': {'latitude': 48.372763, 'longitude': 17.373933, 'altitude': 100000},
    'velocity': {'x': -8682, 'y': 28657, 'z': -2755},
    'mass': 1,
    'time': '2025-10-01T20:20:20',
    'duration': 2.0,
}


def jacobi(position, velocity):
    """ The energy that is conserved in a rotating frame: kinetic, gravitational and centrifugal. """
    spin = np.cross(OMEGA, position)
    return (0.5 * np.sum(velocity ** 2, axis=-1) - GM / np.linalg.norm(position, axis=-1)
            - 0.5 * np.sum(spin ** 2, axis=-1))


def test_linear_is_what_meteor_simulate_always_flew():
    old = Meteor.create_from_yaml(CONFIG)
    old.simulate(40, 0.05 * u.s)
    expected = np.column_stack([old.position.x.to_value(u.m), old.position.y.to_value(u.m),
                                old.position.z.to_value(u.m)])
    state = LinearFlight(CONFIG).at(np.arange(41) * 0.05)
    np.testing.assert_allclose(state.position, expected, atol=1e-3)


def test_the_config_names_its_model_and_linear_is_the_default():
    assert isinstance(flight(CONFIG), LinearFlight)
    assert isinstance(flight(CONFIG | {'model': 'ballistic'}), BallisticFlight)
    with pytest.raises(ValueError, match='Unknown flight model'):
        flight(CONFIG | {'model': 'warp'})


def test_ballistic_conserves_the_jacobi_integral():
    state = BallisticFlight(CONFIG).at(np.linspace(0, 2, 21))
    energy = jacobi(state.position, state.velocity)
    assert np.ptp(energy) / abs(energy[0]) < 1e-11


def test_ballistic_falls_away_from_linear_as_its_acceleration_says():
    # To second order the difference is a0 t^2 / 2, a0 being gravity, Coriolis and centrifugal at
    # the start. Coriolis on 30 km/s is 4.4 m/s2, nearly half of g, so it is not gravity alone.
    seconds = np.linspace(0, 2, 21)
    ballistic, linear = BallisticFlight(CONFIG).at(seconds), LinearFlight(CONFIG).at(seconds)
    start = LinearFlight(CONFIG).at([0.0])
    a0 = rotating_frame_acceleration(start.position[0], start.velocity[0])
    # The third order is the gravity gradient along the path, GM/r^3 * v, about 0.04 m/s3 here:
    # j t^3 / 6 is 0.06 m at two seconds
    np.testing.assert_allclose(ballistic.position - linear.position, 0.5 * np.outer(seconds ** 2, a0),
                               atol=0.1)
    assert np.linalg.norm(ballistic.position[-1] - linear.position[-1]) > 10


def test_an_integrated_flight_is_read_only_within_its_span():
    with pytest.raises(ValueError, match='covers 0 to 2.000 s'):
        BallisticFlight(CONFIG).at([2.5])


def test_the_light_peaks_at_the_configured_magnitude():
    state = LinearFlight(CONFIG | {'magnitude': -3.0}).at(np.linspace(0, 2, 801))
    assert state.magnitude.min() == pytest.approx(-3.0, abs=1e-4)
    assert state.seconds[np.argmin(state.magnitude)] == pytest.approx(2 * 5 / 8, abs=0.01)


ABLATING = {
    'model': 'ablation',
    'location': {'latitude': 48.37, 'longitude': 17.37, 'altitude': 130000},
    'velocity': {'x': -8682, 'y': 28657, 'z': -12755},
    'mass': 0.001,
    'time': '2025-10-01T20:20:20',
}


def test_the_geodetic_height_is_astropys():
    from astropy.coordinates import EarthLocation
    points = EarthLocation.from_geodetic([17.4, -70.7, 155.0, 0.0] * u.deg, [48.4, -30.2, -31.1, 89.9] * u.deg,
                                         [130e3, 80e3, 0.0, 10e3] * u.m)
    positions = np.column_stack([points.x.to_value(u.m), points.y.to_value(u.m), points.z.to_value(u.m)])
    np.testing.assert_allclose(geodetic_height(positions), [130e3, 80e3, 0.0, 10e3], atol=1e-3)


def test_without_air_ablation_is_ballistic(monkeypatch):
    import models.flight
    monkeypatch.setattr(models.flight, 'us1976_density', lambda height: np.zeros_like(np.asarray(height, dtype=float)))
    config = ABLATING | {'duration': 2.0}
    seconds = np.linspace(0, 2, 11)
    ablating, ballistic = AblationFlight(config).at(seconds), BallisticFlight(config).at(seconds)
    np.testing.assert_allclose(ablating.position, ballistic.position, atol=1e-3)
    np.testing.assert_allclose(ablating.mass, 0.001)
    assert np.all(ablating.power == 0)


def test_a_gram_at_32_km_s_burns_up_where_meteors_do():
    meteor = AblationFlight(ABLATING)
    state = meteor.at(np.linspace(0, meteor.end(), 400))
    heights = geodetic_height(state.position)
    speed = np.linalg.norm(state.velocity, axis=1)
    brightest = np.argmax(state.power)
    # Ends in the meteor layer, having lost nearly everything
    assert 65e3 < heights[-1] < 95e3
    assert state.mass[-1] < 1e-5 * state.mass[0]
    # Mass only ever goes, and the speed only falls once there is air to slow it
    assert np.all(np.diff(state.mass) <= 0)
    assert speed[-1] < 0.9 * speed[0]
    # Brightest in the 70 to 100 km a gram reaches, at roughly the magnitude one has
    assert 70e3 < heights[brightest] < 100e3
    assert -4 < state.magnitude[brightest] < 1


def test_the_luminous_efficiency_is_a_few_percent_and_nothing_below_the_excitation_threshold():
    tau = luminous_efficiency(np.array([5000.0, 20000.0, 40000.0, 70000.0]))
    assert tau[0] == 0
    assert np.all((tau[1:] > 0.001) & (tau[1:] < 0.1))


def test_a_pinned_luminous_efficiency_is_used():
    pinned = AblationFlight(ABLATING | {'luminous_efficiency': 0.01})
    seconds = np.linspace(0, pinned.end(), 50)
    state = pinned.at(seconds)
    lost = -np.gradient(state.mass, seconds)
    speed = np.linalg.norm(state.velocity, axis=1)
    np.testing.assert_allclose(state.power[5:-5], (0.01 * speed ** 2 / 2 * lost)[5:-5], rtol=0.05)


def test_a_light_curve_is_followed_and_dark_outside_it():
    """ A measured fireball's brightening and flare, as [seconds, absolute magnitude]: no smooth shape gives one """
    curve = [[0.1, 2.0], [0.5, -2.0], [0.9, -8.0], [1.0, 0.0]]
    meteor = LinearFlight(CONFIG | {'light_curve': curve})
    state = meteor.at(np.array([0.05, 0.1, 0.3, 0.7, 0.9, 1.05]))
    assert state.magnitude[1:5] == pytest.approx([2.0, 0.0, -5.0, -8.0], abs=1e-9)
    assert np.isinf(state.magnitude[0]) and np.isinf(state.magnitude[5])
    assert meteor.duration() == pytest.approx(1.0)
