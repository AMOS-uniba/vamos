"""
The flight models (models/flight.py): `linear` is what vamos always flew, `ballistic` adds gravity
and the rotating frame, and both are read back at arbitrary times.
"""
import numpy as np
import pytest
from astropy import units as u

from models.flight import (
    GM,
    OMEGA,
    BallisticFlight,
    LinearFlight,
    flight,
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
