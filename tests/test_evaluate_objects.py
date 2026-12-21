"""
evaluate_objects.py: what is matched to what. The table is only as honest as the matching.
"""
from types import SimpleNamespace as Thing

from evaluate_objects import match

VIDEO = {'width': 800, 'height': 600}


def point(frame, x, y):
    return Thing(frame=frame, x=x, y=y)


def found(objects, stars=()):
    return Thing(objects=objects, stars=[Thing(x=x, y=y) for x, y in stars])


def truth(objects, meteor=()):
    return {'video': VIDEO, 'frames': list(meteor), 'objects': objects}


def test_a_satellite_is_matched_to_the_track_along_it():
    path = [{'frame': f, 'x': 300 + f, 'y': 300.0, 'counts': 100} for f in range(10)]
    near = Thing(kind='satellite', frames=[point(f, 301 + f, 300.5) for f in range(10)])
    far = Thing(kind='aeroplane', frames=[point(f, 340 + f, 300.0) for f in range(10)])
    result = match(truth([{'kind': 'satellite', 'frames': path}]), found([far, near]), 3.0)
    assert result == {'pairs': [('satellite', 'satellite')], 'false': ['aeroplane']}


def test_a_reflection_among_the_reference_stars_is_static():
    spot = [{'frame': f, 'x': 200.5, 'y': 250.5, 'counts': 80} for f in range(5)]
    result = match(truth([{'kind': 'reflection', 'frames': spot}]), found([], stars=[(201.0, 250.0)]), 3.0)
    assert result['pairs'] == [('reflection', 'static')]


def test_a_spike_must_be_in_its_own_frame():
    spike = [{'frame': 7, 'x': 400.5, 'y': 300.5, 'counts': 200},
             {'frame': 7, 'x': 401.5, 'y': 300.5, 'counts': 90, 'part': True}]
    elsewhere = Thing(kind='spike', frames=[point(8, 400.5, 300.5)])
    result = match(truth([{'kind': 'spike', 'frames': spike}]), found([elsewhere]), 3.0)
    assert result == {'pairs': [('spike', 'missed')], 'false': ['spike']}


def test_outside_the_lens_nothing_counts():
    corner = [{'frame': f, 'x': 10.5, 'y': 10.5, 'counts': 100} for f in range(5)]
    assert match(truth([{'kind': 'hot_pixel', 'frames': corner}]), found([]), 3.0)['pairs'] == []
