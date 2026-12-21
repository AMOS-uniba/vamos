#!/usr/bin/env python
"""
How well valdo tells the lights on a video apart: films with a random population of everything that
is not a star (models/lights.py), and a meteor in some, run through valdo, and each thing in the truth
matched to what valdo called it.

    uv run python evaluate_objects.py --clips 16 --jobs 8 -o out/objects

prints a table, truth kind by valdo's class, and keeps each clip's video, truth and document in the
output directory so that a surprising row can be looked at.

**Matching.**
- A moving thing (meteor, satellite, aeroplane) is matched to the valdo track whose positions lie
  within `--radius` pixels of the truth's, in the median over the frames both have, with the largest
  overlap.
- A reflection or a hot pixel, being fixed, is matched to a valdo source within the radius of it.
  Since valdo lists a static source that is not a hot pixel as a reference star and not as an object,
  a reflection found that way counts as `static`.
- A spike is matched to a one-frame event in its own frame.
- Whatever valdo found that matches nothing is counted as a false positive, by its class.
- Only what is inside the lens's circle counts: valdo looks nowhere else, deliberately, and a hot
  pixel in the corner of the frame is nobody's business.
"""
import argparse
import datetime
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from film import film
from models.lights import population

MOVING = ('meteor', 'satellite', 'aeroplane')
COLUMNS = ('meteor', 'satellite', 'aeroplane', 'static', 'hot_pixel', 'spike', 'flash', 'unknown', 'missed')


def render(job):
    """ One clip: film it, run valdo, and return what matched what """
    from valdo import document
    from valdo.pipeline import Pipeline
    from valdo.video import open_video

    number, settings = job
    directory = Path(settings['output'])
    rng = np.random.default_rng([settings['seed'], number])
    width, height = settings['size']
    objects = population(rng, settings['population'], width=width, height=height, duration=settings['duration'])
    meteor = settings['meteor'] if rng.random() < settings['meteor_share'] else None
    options = {'width': width, 'height': height, 'seed': int(settings['seed'] * 1000 + number),
               'time': settings['time'], 'duration': settings['duration'], 'objects': objects}
    video, truth_path = directory / f'{number:03d}.avi', directory / f'{number:03d}.yaml'
    _, truth = film(meteor, settings['observer'], settings['renderer'], video, truth_path, options)
    start = datetime.datetime.fromisoformat(truth['video']['start'])
    found = Pipeline().run(open_video(video), start, truth['video']['exposure_offset'])
    document.write(found, directory / f'{number:03d}.valdo.yaml')
    return match(truth, found, settings['radius'])


def inside_lens(truth: dict, x: float, y: float) -> bool:
    """ Within the horizon's circle, a little inside the tube's edge, where valdo's lens mask lets it look """
    width, height = truth['video']['width'], truth['video']['height']
    return math.hypot(x - width / 2, y - height / 2) <= 0.92 * height / 2


def match(truth: dict, found, radius: float) -> dict:
    """ {'pairs': [(truth kind, valdo class)], 'false': [valdo class, ...]} """
    objects = list(found.objects)
    used = set()
    pairs = []

    def moving_distance(entries, item):
        here = {point.frame: (point.x, point.y) for point in item.frames}
        shared = [math.hypot(here[e['frame']][0] - e['x'], here[e['frame']][1] - e['y'])
                  for e in entries if e['frame'] in here]
        return (float(np.median(shared)) if shared else math.inf), len(shared)

    things = []
    if truth['frames']:
        things.append(('meteor', truth['frames']))
    for entry in truth['objects']:
        things.append((entry['kind'], entry['frames']))

    for kind, entries in things:
        entries = [e for e in entries if inside_lens(truth, e['x'], e['y'])]
        if not entries:
            continue
        if kind in MOVING:
            best, best_overlap = None, 0
            for index, item in enumerate(objects):
                if index in used or item.kind not in (*MOVING, 'unknown'):
                    continue
                distance, overlap = moving_distance(entries, item)
                if distance <= radius and overlap > best_overlap:
                    best, best_overlap = index, overlap
            if best is None:
                pairs.append((kind, 'missed'))
            else:
                used.add(best)
                pairs.append((kind, objects[best].kind))
        elif kind in ('reflection', 'hot_pixel'):
            x, y = entries[0]['x'], entries[0]['y']
            hit = next((index for index, item in enumerate(objects) if index not in used
                        and item.kind in ('hot_pixel', 'static') and item.frames
                        and math.hypot(item.frames[0].x - x, item.frames[0].y - y) <= radius), None)
            if hit is not None:
                used.add(hit)
                pairs.append((kind, objects[hit].kind))
            elif any(math.hypot(star.x - x, star.y - y) <= radius for star in found.stars):
                pairs.append((kind, 'static'))
            else:
                pairs.append((kind, 'missed'))
        elif kind == 'spike':
            for event in (e for e in entries if not e.get('part')):
                hit = next((index for index, item in enumerate(objects) if index not in used
                            and item.kind in ('spike', 'flash') and item.frames
                            and item.frames[0].frame == event['frame']
                            and math.hypot(item.frames[0].x - event['x'], item.frames[0].y - event['y']) <= radius),
                           None)
                if hit is not None:
                    used.add(hit)
                pairs.append(('spike', objects[hit].kind if hit is not None else 'missed'))
    false = [item.kind for index, item in enumerate(objects) if index not in used]
    return {'pairs': pairs, 'false': false}


def table(results: list[dict]) -> str:
    kinds = ('meteor', 'satellite', 'aeroplane', 'reflection', 'hot_pixel', 'spike')
    counts = {kind: dict.fromkeys(COLUMNS, 0) for kind in kinds}
    for result in results:
        for kind, judged in result['pairs']:
            counts[kind][judged] += 1
    false = dict.fromkeys(COLUMNS[:-1], 0)
    for result in results:
        for judged in result['false']:
            false[judged] += 1
    width = max(len(c) for c in COLUMNS) + 1
    lines = ['truth \\ valdo'.ljust(14) + ''.join(c.rjust(width) for c in COLUMNS)]
    for kind in kinds:
        lines.append(kind.ljust(14) + ''.join(str(counts[kind][c]).rjust(width) for c in COLUMNS))
    lines.append('nothing'.ljust(14) + ''.join(str(false.get(c, '')).rjust(width) for c in COLUMNS))
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="valdo's classes against vamos's truth, on random films")
    parser.add_argument('-o', '--output', required=True, help="a directory for the clips")
    parser.add_argument('--clips', type=int, default=8)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--size', default='800x600')
    parser.add_argument('--duration', type=float, default=4.0)
    parser.add_argument('--time', default='2025-10-21T21:00:00', help="the epoch, ISO UTC (a moonless night)")
    parser.add_argument('--population', default='satellite=2,aeroplane=1,reflection=1,hot_pixel=2,spike=1')
    parser.add_argument('--meteor', default='config/meteors/ago-arbo.yaml', help="put in some of the clips")
    parser.add_argument('--meteor-share', type=float, default=0.5)
    parser.add_argument('--observer', default='config/observers/knm.yaml')
    parser.add_argument('--renderer', default='config/renderers/default.yaml')
    parser.add_argument('--radius', type=float, default=3.0, help="[px] how close a match must be")
    args = parser.parse_args(argv)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    meteor = yaml.safe_load(open(args.meteor))
    meteor = meteor | {'time': args.time} if 'time' in meteor else meteor
    settings = {
        'output': str(output), 'seed': args.seed, 'size': tuple(int(v) for v in args.size.lower().split('x')),
        'duration': args.duration, 'time': args.time, 'radius': args.radius, 'meteor_share': args.meteor_share,
        'population': {kind: int(n) for kind, n in (item.split('=') for item in args.population.split(','))},
        'meteor': meteor, 'observer': yaml.safe_load(open(args.observer)),
        'renderer': yaml.safe_load(open(args.renderer)),
    }
    jobs = [(number, settings) for number in range(args.clips)]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(render, jobs))
    (output / 'results.yaml').write_text(yaml.safe_dump(
        [{'clip': n, 'pairs': [list(p) for p in r['pairs']], 'false': r['false']} for n, r in enumerate(results)]))
    print(table(results))


if __name__ == '__main__':
    main()
