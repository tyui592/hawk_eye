"""Recover missing observations without replacing any selected Phase 4 point."""

from dataclasses import dataclass
from itertools import groupby
import math

import numpy as np

from hawk_eye.pipelines.adaptive_court import image_transform


@dataclass(frozen=True)
class RecoveryConfig:
    """Gates in seconds or reference pixels at 1280px width."""

    edge_seconds: float = 0.8
    bridge_seconds: float = 0.16
    max_speed: float = 90.0
    candidate_radius: float = 6.0
    interpolation_floor: float = 0.25
    fast_interpolation_floor: float = 0.4
    max_interpolation_error: float = 7.0
    max_skip: int = 3


def _view(camera: list[dict], start: int, end: int, height: float) -> dict:
    """Express each image in the last view of a short reliable window."""
    matrices = {end: np.eye(3)}
    for t in range(end, start, -1):
        step = image_transform(camera[t], (height, 1280))
        if step is None:
            return {}
        matrices[t - 1] = matrices[t] @ step
    return matrices


def _anchor(rows: list[dict], t: int, direction: int) -> int:
    """Use up to two further positions on the same uninterrupted track."""
    other = t
    for _ in range(2):
        nxt = other + direction
        if not 0 <= nxt < len(rows) or rows[nxt]['track_id'] != rows[t]['track_id']:
            break
        other = nxt
    return other


def _nearest(points: list[dict], matrix: np.ndarray, scale: float,
             target: np.ndarray, radius: float) -> tuple[int, np.ndarray] | None:
    """Choose a spatially supported observation, with score breaking close ties."""
    best = None
    cost = math.inf
    for rank, p in enumerate(points, 1):
        pos = (matrix @ [scale * p['x'], scale * p['y'], 1.0])[:2]
        distance = np.linalg.norm(pos - target)
        value = distance - 2 * p['score']
        if distance <= radius and value < cost:
            best = rank, pos
            cost = value
    return best


def _bridge(start: int, stop: int, xy: dict, candidates: list[dict],
            matrices: dict, scale: float, fps: float, config: RecoveryConfig,
            anchor_quality: float) -> dict:
    """Check both sides of an interior gap, allowing one abrupt velocity change."""
    left, right = start - 1, stop
    span = right - left
    step = (xy[right] - xy[left]) / span
    speed = np.linalg.norm(step)
    if speed * fps / 30 > config.max_speed:
        return {}
    first, last = min(xy), max(xy)
    if first == left or last == right:
        return {}
    before = (xy[left] - xy[first]) / (left - first)
    after = (xy[last] - xy[right]) / (last - right)
    error, worst = sorted(np.linalg.norm(step - v) for v in (before, after))
    if error > 6 + 0.30 * speed or (span > 3 and worst > 6 + 0.3 * speed):
        return {}
    quality_floor = (config.fast_interpolation_floor if speed > 20
                     else config.interpolation_floor)
    can_interpolate = (
        span <= 3 and speed >= 0.8 and anchor_quality >= quality_floor
        and error <= min(config.max_interpolation_error, 3 + 0.20 * speed)
        and (span == 2 or worst <= config.max_interpolation_error)
    )
    result = {}
    for t in range(start, stop):
        target = xy[left] + (t - left) * step
        match = _nearest(candidates[t]['candidates'], matrices[t], scale,
                         target, config.candidate_radius)
        if match is not None:
            rank, point = match
            result[t] = rank, point + 0.10 * step
        elif can_interpolate:
            result[t] = None, target
    return result


def _isolated_run(gap: list[int], candidates: list[dict], matrices: dict,
                  scale: float, fps: float, config: RecoveryConfig) -> dict:
    """Find one unambiguous moving ball between disconnected tracks."""
    points = {}
    for t in gap:
        options = candidates[t]['candidates']
        if not options:
            continue
        top = options[0]
        sources = top.get('sources', {})
        if (top['score'] >= 0.35 and sources.get('yellow', 0) >= 0.2
                and sources.get('near', 0) >= 0.15):
            points[t] = (matrices[t] @ [top['x'] * scale, top['y'] * scale, 1])[:2]
    runs = []
    for supported, times in groupby(gap, key=points.__contains__):
        indices = list(times)
        if not supported or len(indices) < max(5, round(config.bridge_seconds * fps)):
            continue
        velocity = np.diff([points[t] for t in indices], axis=0) * fps / 30
        speeds = np.linalg.norm(velocity, axis=1)
        if speeds.min() < 4 or speeds.max() > config.max_speed:
            continue
        # Permit one vertical reversal, with little sideways displacement.
        changes = np.diff(velocity, axis=0)
        turns = np.flatnonzero(np.linalg.norm(changes, axis=1) > 6)
        if len(turns) > 1:
            continue
        if len(turns):
            a, b = velocity[turns[0]:turns[0] + 2]
            if a[1] * b[1] >= 0 or max(abs(a[0]), abs(b[0])) > 3:
                continue
        runs.append({t: (1, points[t]) for t in indices})
    return runs[0] if len(runs) == 1 else {}


def _turn(t: int, direction: int, dt: int, position: np.ndarray,
          candidates: list[dict], matrices: dict, scale: float,
          radius: float) -> tuple[int, np.ndarray] | None:
    """Accept a wider turn only if two later observations confirm the new line."""
    if dt > 2 or t + direction * 2 not in matrices:
        return None
    options = []
    for rank, p in enumerate(candidates[t]['candidates'], 1):
        pos = (matrices[t] @ [scale * p['x'], scale * p['y'], 1.0])[:2]
        velocity = (pos - position) / dt
        if not 2 <= np.linalg.norm(velocity) <= 3 * radius:
            continue
        last = pos
        for offset in (1, 2):
            j = t + direction * offset
            match = _nearest(candidates[j]['candidates'], matrices[j], scale,
                             last + velocity, radius * 0.8)
            if match is None:
                break
            velocity = match[1] - last
            last = match[1]
        else:
            options.append((rank, pos))
    return options[0] if len(options) == 1 else None


def _extend(times: range, xy: dict, candidates: list[dict], matrices: dict,
            scale: float, fps: float, config: RecoveryConfig) -> dict:
    """Walk outwards from an established path, never emitting extrapolations."""
    direction = times.step
    current = times.start - direction
    previous = min(xy) if direction > 0 else max(xy)
    if previous == current:
        return {}
    velocity = (xy[current] - xy[previous]) / abs(current - previous)
    position = xy[current]
    result = {}
    for t in times:
        dt = abs(t - current)
        if dt > config.max_skip + 1:
            break
        speed = np.linalg.norm(velocity)
        target = position + dt * velocity
        radius = (config.candidate_radius + speed * 0.15) * math.sqrt(dt)
        match = _nearest(candidates[t]['candidates'], matrices[t], scale, target, radius)
        if match is None and result:
            match = _turn(t, direction, dt, position, candidates, matrices,
                          scale, config.candidate_radius)
        if match is None:
            continue
        rank, point = match
        movement = (point - position) / dt
        step = np.linalg.norm(movement) * fps / 30
        if not 0.65 < step <= config.max_speed:
            continue
        if dt > 1 and np.linalg.norm(movement - velocity) <= 3 + 0.20 * speed:
            for offset in range(1, dt):
                result[current + direction * offset] = None, position + offset * movement
        result[t] = rank, point
        velocity = movement
        position = point
        current = t
    return result


def recover(tracks: list[dict], candidates: list[dict], camera: list[dict],
            shape: tuple[int, int], fps: float,
            config: RecoveryConfig = RecoveryConfig()) -> list[dict]:
    """Repair bounded gaps and clip ends from the original, immutable decisions."""
    if not (len(tracks) == len(candidates) == len(camera)):
        raise ValueError('frame count mismatch')
    if min(shape) <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('invalid video geometry')
    height, width = shape
    scale = 1280 / width
    out = [dict(r) for r in tracks]
    next_id = max((row['track_id'] or 0 for row in tracks), default=0) + 1
    for missing, indices in groupby(range(len(tracks)),
                                    key=lambda i: tracks[i]['source'] == 'missing'):
        if not missing:
            continue
        gap = list(indices)
        start, stop = gap[0], gap[-1] + 1
        left = start - 1
        right = stop
        edge = start == 0 or stop == len(tracks)
        if start == 0 and stop == len(tracks):
            continue
        anchors = [t for t in (left, right) if 0 <= t < len(tracks)]
        ids = {tracks[t]['track_id'] for t in anchors}
        if None in ids or any(tracks[t]['source'] != 'observed' for t in anchors):
            continue
        isolated = len(ids) == 2
        limit = config.edge_seconds if edge or isolated else config.bridge_seconds
        if len(gap) > max(1, round(fps * limit)):
            continue
        first = _anchor(tracks, left, -1) if left >= 0 else 0
        last = _anchor(tracks, right, 1) if right < len(tracks) else stop - 1
        if any(row['shot'] != tracks[first]['shot'] or row['state'] == 'NON_PLAY'
               for row in tracks[first:last + 1]):
            continue
        matrices = _view(camera, first, last, height * scale)
        if not matrices:
            continue
        xy = {}
        for i in range(first, last + 1):
            if tracks[i]['position'] is not None:
                point = np.asarray(tracks[i]['position']) * scale
                xy[i] = (matrices[i] @ [*point, 1.0])[:2]
        track_id = tracks[anchors[0]]['track_id']
        if isolated:
            repairs = _isolated_run(gap, candidates, matrices, scale, fps, config)
            if repairs:
                track_id = next_id
                next_id += 1
        elif edge:
            times = range(start, stop) if start else range(stop - 1, -1, -1)
            repairs = _extend(times, xy, candidates, matrices, scale, fps, config)
        else:
            quality = min(candidates[t]['candidates'][tracks[t]['rank'] - 1]['score']
                          for t in anchors)
            repairs = _bridge(start, stop, xy, candidates, matrices, scale, fps,
                              config, quality)
        for t, (rank, point) in repairs.items():
            x, y = np.linalg.solve(matrices[t], [*point, 1.0])[:2] / scale
            if 0 <= x < width and 0 <= y < height:
                out[t].update(position=[float(x), float(y)], rank=rank,
                              track_id=track_id,
                              score=1.0 if rank else 0.75,
                              source='recovered' if rank else 'interpolated')
    return out
