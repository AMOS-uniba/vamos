"""
evaluate_objects.py: what is matched to what. The table is only as honest as the matching.
"""
from types import SimpleNamespace as Thing

from evaluate_objects import match

VIDEO = {'width': 800, 'height': 600}


def point(frame, x, y):
    return {'frame': frame, 'x': x, 'y': y, 'flux': 1.0}


def thing(label, geometry, path):
    return Thing(label=label, geometry=geometry, path=path)


def found(objects):
    return Thing(objects=objects)


def truth(objects, meteor=()):
    return {'video': VIDEO, 'frames': list(meteor), 'objects': objects}


def test_a_satellite_is_matched_to_the_track_along_it():
    path = [{'frame': f, 'x': 300 + f, 'y': 300.0, 'counts': 100} for f in range(10)]
    near = thing('moving/satellite', 'path', [point(f, 301 + f, 300.5) for f in range(10)])
    far = thing('moving/aeroplane', 'path', [point(f, 340 + f, 300.0) for f in range(10)])
    result = match(truth([{'kind': 'satellite', 'frames': path}]), found([far, near]), 3.0)
    assert result == {'pairs': [('satellite', 'satellite')], 'false': ['aeroplane']}


def test_a_reflection_is_a_static_point_and_a_star_is_no_false_positive():
    spot = [{'frame': f, 'x': 200.5, 'y': 250.5, 'counts': 80} for f in range(5)]
    there = thing('static/unknown', 'point', [point(-1, 201.0, 250.0)])
    star = thing('static/unknown', 'point', [point(-1, 300.0, 300.0)])
    result = match(truth([{'kind': 'reflection', 'frames': spot}]), found([star, there]), 3.0)
    assert result == {'pairs': [('reflection', 'static')], 'false': []}


def test_a_spike_must_be_in_its_own_frame():
    spike = [{'frame': 7, 'x': 400.5, 'y': 300.5, 'counts': 200},
             {'frame': 7, 'x': 401.5, 'y': 300.5, 'counts': 90, 'part': True}]
    elsewhere = thing('sensor/spike', 'point', [point(8, 400.5, 300.5)])
    result = match(truth([{'kind': 'spike', 'frames': spike}]), found([elsewhere]), 3.0)
    assert result == {'pairs': [('spike', 'missed')], 'false': ['spike']}


def test_outside_the_lens_nothing_counts():
    corner = [{'frame': f, 'x': 10.5, 'y': 10.5, 'counts': 100} for f in range(5)]
    assert match(truth([{'kind': 'hot_pixel', 'frames': corner}]), found([]), 3.0)['pairs'] == []
