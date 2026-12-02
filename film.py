#!/usr/bin/env python
"""
A meteor on video, as an AMOS camera would record it, and the truth in pixels to hold a detector to.

The same flight generate.py observes (models/flight.py), seen from one observer through the same true
plate plates.py fits to -- refracted as the stars are -- and drawn by Scene: stars from the catalogue,
the sky, the Moon, the meteor smeared over each exposure with its wake, and the camera's noise in
electrons. Frames go to FFmpeg as uncompressed 8-bit grayscale, Y800 in an AVI, as a station writes
them; or compressed, for later.

Two files come out:

    the video                   `frames` frames at the renderer's `fps`, each stamped at the **start**
                                of its exposure (`exposure_offset` in the truth says how far after the
                                stamp the middle is)
    vamos-video-truth/1         per frame, where the meteor's head was at the middle of the exposure,
                                where at its start and end, how much prompt light it put on the sensor
                                in counts before any noise, and whether anything near it was clipped;
                                the stars drawn, with their positions and counts; the plate, the pixel
                                size, and the flight -- enough to go on from a detector's output to a
                                plate fit and a trajectory, and hold the end against the start

**Pixel coordinates in the truth are valdo's** (and the amos-identification/1 format's): x right, y up
from the bottom edge, pixel (i, j) covering [i, i+1) x [j, j+1). Scene works with pixel centres at
integers, so a Scene position plus a half is a truth position. The video stores the top row first.

The plate's scale is chosen so that its horizon falls at `horizon` of half the frame's height, as on
an AMOS camera -- unless the observer gives its real plate with its `pixel` size, as fitted to a
station's stars; `pixel` in the truth is that size in millimetres, and the sensor's centre is at
(width/2, height/2) in truth pixels -- what a plate fit's ScalingShifter needs.

Reproducible: every frame's noise is drawn from a generator seeded from `seed` and its own index.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml
from astropy import units as u
from astropy.coordinates import EarthLocation
from demeteor.catalogue import Catalogue
from demeteor.fitting.driver import plate_from_degrees
from demeteor.projections.shifters import ScalingShifter

import plates
from effects import airmass, brightness
from generate import iso, location_of, topocentric
from models.detector import Detector
from models.flight import flight as make_flight
from models.scene import Scene
from models.skypointsource import SkyPointSource

TRUTH_FORMAT = 'vamos-video-truth/1'

DEFAULTS = dict(
    seed=0,
    width=None,             # override the renderer's resolution, for small test videos
    height=None,
    horizon=0.96,           # where the horizon falls, as a fraction of half the frame's height
    padding=(0.25, 0.25),   # [s] of frames before the meteor begins and after it ends
    sampling=0.001,         # [s] between the flight's samples, which Scene interpolates
    codec='rawvideo',       # 'rawvideo' (Y800 AVI), 'ffv1', or 'libx264'
    crf=None,               # for libx264
    star_limit=6.0,         # stars in the truth: brighter than this
)


def scaled(plate: dict, height: int, horizon: float) -> tuple:
    """ The projection, and the pixel size [mm] that puts its horizon `horizon` of the way to the edge. """
    projection = plate_from_degrees(plate)
    azimuths = np.radians(np.arange(0, 360, 5.0))
    mx, my = projection.invert(np.full(azimuths.size, np.pi / 2), azimuths)
    radius = float(np.max(np.hypot(mx, my)))
    return projection, radius / (horizon * height / 2)


def to_pixels(projection, scaler, altitude, azimuth):
    """ Apparent degrees to truth pixels (valdo's convention) """
    mx, my = projection.invert(np.pi / 2 - np.radians(altitude), np.radians(azimuth))
    x, y = scaler.invert(mx, my)
    return x + 0.5, y + 0.5


def film(meteor_config: dict, observer: dict, renderer: dict, video_path, truth_path, options: dict | None = None):
    options = DEFAULTS | (options or {})
    seed = int(options['seed'])
    width = int(options['width'] or renderer['detector']['xres'])
    height = int(options['height'] or renderer['detector']['yres'])
    fps = float(renderer['detector'].get('fps', 20))
    exposure = float(renderer['detector']['exposure'])

    meteor = make_flight(meteor_config)
    location = location_of(observer)
    rng = np.random.default_rng(seed)
    plate = plates.true_plate(observer, rng)
    if 'pixel' in observer:
        # A real camera's plate, fitted at its own pixel size [mm]: taken as it is, not rescaled
        projection, pixel = plate_from_degrees(plate), float(observer['pixel'])
    else:
        projection, pixel = scaled(plate, height, options['horizon'])
    # Scene's pixel centres are at integers, so the sensor's centre is at (width - 1) / 2 there,
    # which is width / 2 in truth pixels
    scaler = ScalingShifter(x0=(width - 1) / 2, y0=(height - 1) / 2, xs=pixel, ys=pixel)

    end = meteor.end() if hasattr(meteor, 'end') else meteor.duration()
    before, after = options['padding']
    stamps = np.arange(-before, end + after, 1 / fps)               # seconds from the epoch
    middles = stamps + exposure / 2

    # The flight, densely, as Scene's source: apparent position and flux at the aperture
    wake = renderer.get('wake') or {}
    reach = Scene.WAKE_REACH * float(wake.get('decay', 0.0))
    samples = np.arange(-reach - exposure, end + exposure, options['sampling'])
    samples = samples[(samples >= 0) & (samples <= end)]
    state = meteor.at(samples)
    seen = topocentric(state.position, meteor.epoch + samples * u.s, location)
    altitude = plates.refract(seen.alt.to_value(u.deg))
    distance = seen.distance.to_value(u.m)
    magnitude = state.magnitude + 5 * np.log10(distance / 100e3)
    flux = np.nan_to_num(brightness.flux_from_magnitude(magnitude), nan=0.0, posinf=0.0)
    source = SkyPointSource(altitude * u.deg, seen.az.to(u.deg), distance * u.m, flux * u.W / u.m ** 2,
                            meteor.epoch + samples * u.s)

    # A smaller frame over the same sky has larger pixels, each seeing more of it: the gain comes down
    # by the pixel's area, so that the sky sits at the counts it has at the renderer's own size
    camera = dict(renderer['detector'])
    shrink = (int(renderer['detector']['yres']) / height) ** 2
    if shrink != 1 and not str((camera.get('intensifier') or {}).get('gain', '')).lower() == 'auto':
        camera['intensifier'] = dict(camera.get('intensifier') or {})
        camera['intensifier']['gain'] = float(camera['intensifier'].get('gain', 10000.0)) / shrink
    detector = Detector(optics=renderer.get('optics') or {}, detector=camera)
    catalogue = Catalogue.bundled()
    settings = dict(sky=renderer.get('sky') or {}, detector=detector, psf=renderer.get('psf') or {},
                    subsamples=int(renderer.get('subsamples', 8)), wake=wake)

    frames = []
    for index, middle in enumerate(middles):
        np.random.seed([seed, index])          # Detector draws from numpy's global generator
        scene = Scene(width, height, projection=projection, scaler=scaler, location=location, catalogue=catalogue,
                      time=meteor.epoch + middle * u.s, **settings)
        scene.build([source])
        readout = detector.readout(scene.data, scene.xs, scene.ys)
        frames.append(np.flip(readout, axis=0).astype(np.uint16 if detector.saturation > 255 else np.uint8))
    frames = np.stack(frames)
    write_video(frames, fps, video_path, options)

    truth = {
        'format': TRUTH_FORMAT,
        'seed': seed,
        'video': {'file': Path(video_path).name, 'width': width, 'height': height, 'frames': len(frames),
                  'fps': fps, 'exposure': exposure, 'exposure_offset': exposure / 2,
                  'start': iso(meteor.epoch + stamps[0] * u.s), 'codec': options['codec'],
                  'bits': int(detector.bits)},
        'observer': observer,
        'plate': plate,
        'pixel': pixel,
        'centre': {'x': width / 2, 'y': height / 2},
        'meteor': meteor_config | {'model': meteor.name, 'time': iso(meteor.epoch)},
        'epoch': iso(meteor.epoch),
        'frames': frame_truth(meteor, location, projection, scaler, detector, renderer, stamps, exposure, frames),
        'stars': star_truth(catalogue, location, meteor.epoch + float(np.mean(middles)) * u.s, projection, scaler,
                            detector, renderer, width, height, options['star_limit']),
    }
    with open(truth_path, 'w') as handle:
        yaml.safe_dump(truth, handle, sort_keys=False)
    return frames, truth


def counts_per_flux(detector: Detector, renderer: dict, altitude_degrees) -> np.ndarray:
    """ Counts on the sensor, before noise, per W/m2 at the top of the atmosphere """
    transmitted = airmass.transmittance((renderer.get('sky') or {}).get('extinction', airmass.EXTINCTION),
                                        np.radians(np.asarray(altitude_degrees, dtype=float)))
    return detector.photoelectrons(transmitted) * float(detector.gain) * (detector.saturation + 1) / detector.full_well


def apparent(meteor, location: EarthLocation, seconds):
    state = meteor.at(seconds)
    seen = topocentric(state.position, meteor.epoch + seconds * u.s, location)
    magnitude = state.magnitude + 5 * np.log10(seen.distance.to_value(u.m) / 100e3)
    return state, plates.refract(seen.alt.to_value(u.deg)), seen.az.to_value(u.deg), magnitude


def frame_truth(meteor, location, projection, scaler, detector, renderer, stamps, exposure, frames) -> list:
    """ Where the head was at the start, middle and end of each exposure, and its prompt light in counts. """
    end = meteor.end() if hasattr(meteor, 'end') else meteor.duration()
    lingering = float((renderer.get('wake') or {}).get('fraction', 0.0))
    entries = []
    height = frames.shape[1]
    for index, stamp in enumerate(stamps):
        middle = stamp + exposure / 2
        if middle < 0 or middle > end:
            continue
        # The prompt light over the exposure, from the flight sampled across it
        inside = np.clip(np.linspace(stamp, stamp + exposure, 17), 0, end)
        _, alt_in, _, magnitude_in = apparent(meteor, location, inside)
        prompt = (1 - lingering) * np.mean(np.nan_to_num(
            brightness.flux_from_magnitude(magnitude_in) * counts_per_flux(detector, renderer, alt_in), nan=0.0))
        state, alt, az, magnitude = apparent(meteor, location, np.array([max(stamp, 0.0), middle,
                                                                         min(stamp + exposure, end)]))
        x, y = to_pixels(projection, scaler, alt, az)
        if not (0 <= x[1] <= frames.shape[2] and 0 <= y[1] <= height):
            continue
        column, row = int(x[1]), int(height - y[1])
        patch = frames[index, max(row - 3, 0):row + 4, max(column - 3, 0):column + 4]
        entries.append({
            'frame': index,
            'time': iso(meteor.epoch + middle * u.s),
            'x': float(x[1]), 'y': float(y[1]),
            'start': {'x': float(x[0]), 'y': float(y[0])},
            'end': {'x': float(x[2]), 'y': float(y[2])},
            'flux': float(prompt),
            'magnitude': float(magnitude[1]),
            'altitude': float(alt[1]), 'azimuth': float(az[1]),
            'saturated': bool(patch.size and patch.max() >= detector.saturation),
            'position': {axis: float(value) for axis, value in zip('xyz', state.position[1], strict=True)},
            'speed': float(np.linalg.norm(state.velocity[1])),
        })
    return entries


def star_truth(catalogue, location, time, projection, scaler, detector, renderer, width, height, limit) -> list:
    altaz = catalogue.altaz(location, time, masked=False)
    vmag = np.asarray(catalogue.vmag(location, time, masked=False), dtype=float)
    keep = (altaz.alt.degree > 0) & (vmag < limit)
    x, y = to_pixels(projection, scaler, altaz.alt.degree[keep], altaz.az.degree[keep])
    counts = brightness.flux_from_magnitude(vmag[keep]) * counts_per_flux(detector, renderer, altaz.alt.degree[keep])
    inside = (x >= 0) & (x <= width) & (y >= 0) & (y <= height)
    return [{'x': float(a), 'y': float(b), 'magnitude': float(m), 'flux': float(c)}
            for a, b, m, c in zip(x[inside], y[inside], vmag[keep][inside], counts[inside], strict=True)]


def write_video(frames: np.ndarray, fps: float, path, options: dict) -> None:
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError("Writing a video needs ffmpeg")
    count, height, width = frames.shape
    sixteen = frames.dtype == np.uint16
    pixels = 'gray16le' if sixteen else 'gray'
    codec = options['codec']
    output = {'rawvideo': ['-c:v', 'rawvideo', '-vtag', 'Y16 ' if sixteen else 'Y800', '-pix_fmt', pixels],
              'ffv1': ['-c:v', 'ffv1', '-pix_fmt', pixels],
              'libx264': ['-c:v', 'libx264', '-pix_fmt', 'gray', '-crf', str(options['crf'] or 18)]}[codec]
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pixels,
                    '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', *output, str(path)],
                   input=frames.astype('<u2' if sixteen else np.uint8).tobytes(), check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render a meteor's video as one observer's camera records it")
    parser.add_argument('meteor', type=argparse.FileType('r'), help="meteor config (config/meteors/*.yaml)")
    parser.add_argument('observer', type=argparse.FileType('r'), help="observer config (config/observers/*.yaml)")
    parser.add_argument('renderer', type=argparse.FileType('r'), help="camera config (config/renderers/*.yaml)")
    parser.add_argument('-o', '--video', required=True, help="the video to write (.avi for Y800)")
    parser.add_argument('-t', '--truth', required=True, help="the truth to write (YAML)")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--size', help="WIDTHxHEIGHT, overriding the renderer's")
    parser.add_argument('--codec', choices=('rawvideo', 'ffv1', 'libx264'), default='rawvideo')
    parser.add_argument('--crf', type=int)
    args = parser.parse_args(argv)
    options = {'seed': args.seed, 'codec': args.codec, 'crf': args.crf}
    if args.size:
        options['width'], options['height'] = (int(value) for value in args.size.lower().split('x'))
    film(yaml.safe_load(args.meteor), yaml.safe_load(args.observer), yaml.safe_load(args.renderer),
         args.video, args.truth, options)


if __name__ == '__main__':
    main()
