"""Select a single playing ball or no observation across each camera shot."""

from dataclasses import dataclass

import numpy as np

from hawk_eye.pipelines.adaptive_court import image_transform


@dataclass(frozen=True)
class TrackingConfig:
    """Offline path costs and limits at 1280px width and 30fps."""

    max_step: float = 90.0
    link_seconds: float = 0.16
    restart_seconds: float = 0.24
    start_cost: float = 4.0
    gap_cost: float = 0.24
    score_center: float = 0.39
    smooth_bonus: float = 0.45
    turn_cost: float = 1.4
    fill_seconds: float = 0.12
    velocity_offset: float = 0.10
    outside_cost: float = 0.6
    release_height: float = 0.18


def _outside(points: list[dict], court: dict) -> np.ndarray:
    """Soft lateral prior from the visible sidelines, entirely in image space."""
    if not court['court_trusted'] or not points:
        return np.zeros(len(points))
    far_left, far_right, near_left, near_right = np.asarray(court['keypoints'][:4])
    far = (far_left[1] + far_right[1]) / 2
    near = (near_left[1] + near_right[1]) / 2
    if near <= far:
        return np.zeros(len(points))
    x, y = np.array([[p['x'], p['y']] for p in points]).T
    ratio = np.clip((y - far) / (near - far), 0, 1)
    left = far_left[0] + ratio * (near_left[0] - far_left[0])
    right = far_right[0] + ratio * (near_right[0] - far_right[0])
    width = np.maximum(right - left, 1)
    return np.clip((np.maximum(left - x, x - right) / width - 0.20) / 0.25, 0, 1)


@dataclass
class Layer:
    """Scores for each incoming edge, with row zero reserved for a new path."""

    xy: np.ndarray
    scores: np.ndarray
    velocity: np.ndarray
    parents: list[tuple[int, int]]
    previous_edge: np.ndarray


def _advance(layers: list[Layer], transforms: list[np.ndarray], points: list[dict],
             court: dict, scale: float, fps: float, birth: float,
             config: TrackingConfig) -> Layer:
    """Optimize all paths ending in a given pair of observations."""
    t = len(layers)
    xy = np.array([[p['x'], p['y']] for p in points]).reshape(-1, 2) * scale
    reward = np.array([2 * (p['score'] - config.score_center) for p in points])
    reward -= config.outside_cost * _outside(points, court)
    scores = [np.full((1, len(points)), birth - config.start_cost)]
    velocities = [np.zeros((1, len(points), 2))]
    parents = [(-1, -1)]
    previous = [np.zeros((1, len(points)), dtype=int)]
    warp = np.eye(3)
    horizon = max(1, round(fps * config.link_seconds))
    for dt in range(1, min(t, horizon) + 1):
        warp = warp @ transforms[t - dt + 1]
        layer = layers[t - dt]
        if not len(layer.xy) or not points:
            continue
        # Express both velocities in the current image, including camera zoom.
        linear = warp[:2, :2].T
        origin = layer.xy @ linear + warp[:2, 2]
        delta = xy[None, :, :] - origin[:, None, :]
        velocity = delta * (fps / (30 * dt))
        speed = np.linalg.norm(velocity, axis=2)
        prior = layer.velocity @ linear
        error = np.linalg.norm(prior[:, :, None, :] - velocity[None, :, :, :],
                               axis=3)
        # Saturating the turn cost lets a supported path survive a hit or bounce.
        tolerance = 2.6 + 0.22 * speed
        cap = config.turn_cost + (dt - 1) * 0.5
        change = np.minimum((error / tolerance) ** 2, cap)
        transitions = config.smooth_bonus - change
        transitions[0] = 0
        options = layer.scores[:, :, None] + transitions
        best = options.max(axis=0) - (dt - 1) * config.gap_cost
        best -= 2.0 * np.maximum(0, 1 - speed / 0.8)
        best[speed > config.max_step] = -np.inf
        scores.append(best)
        velocities.append(velocity)
        previous.append(options.argmax(axis=0))
        parents.extend((t - dt, i) for i in range(len(layer.xy)))
    return Layer(xy, np.vstack(scores) + reward, np.vstack(velocities), parents,
                 np.vstack(previous))


def _paths(rows: list[dict], courts: list[dict], transforms: list[np.ndarray],
           scale: float, fps: float,
           config: TrackingConfig) -> list[list[tuple[int, int]]]:
    """Trace the best non-overlapping paths, allowing an all-empty solution."""
    layers = []
    # best[k] covers [0, k). A new path must leave a gap after a previous path.
    best = [(0.0, None)]
    reset = max(1, round(fps * config.restart_seconds))
    for t, row in enumerate(rows):
        birth = best[max(0, t - reset)][0]
        layer = _advance(layers, transforms, row['candidates'], courts[t], scale, fps,
                         birth, config)
        layers.append(layer)
        score, end = best[-1]
        if layer.scores.size and layer.scores.max() > score:
            edge, index = np.unravel_index(layer.scores.argmax(), layer.scores.shape)
            score = layer.scores[edge, index]
            end = t, int(edge), int(index)
        best.append((score, end))

    paths = []
    end = best[-1][1]
    while end is not None:
        t, edge, index = end
        path = [(t, index)]
        while edge:
            layer = layers[t]
            parent = layer.parents[edge]
            edge = int(layer.previous_edge[edge, index])
            t, index = parent
            path.append((t, index))
        paths.append(path[::-1])
        end = best[max(0, t - reset)][1]
    return paths[::-1]


def _fill(path: list[tuple[int, int]], records: list[dict],
          transforms: list[np.ndarray], fps: float,
          config: TrackingConfig) -> None:
    """Bridge only short interior gaps supported by motion on both sides."""
    for (a, _), (b, _), (c, _), (d, _) in zip(path, path[1:], path[2:], path[3:]):
        if not 0 < c - b - 1 <= round(config.fill_seconds * fps):
            continue
        if b - a > 4 or d - c > 4:
            continue
        # Transform the four observations into the view at d.
        warps = {d: np.eye(3)}
        for t in range(d - 1, a - 1, -1):
            warps[t] = warps[t + 1] @ transforms[t + 1]
        positions = []
        for t in (a, b, c, d):
            point = np.array([*records[t]['position'], 1.0])
            positions.append((warps[t] @ point)[:2])
        p, q, r, s = positions
        slope = (r - q) / (c - b)
        tolerance = 4.0 + 0.20 * np.linalg.norm(slope)
        if max(np.linalg.norm(slope - (q - p) / (b - a)),
               np.linalg.norm(slope - (s - r) / (d - c))) > tolerance:
            continue
        for t in range(b + 1, c):
            point = np.linalg.solve(warps[t], [*(q + (t - b) * slope), 1.0])
            records[t].update(position=point[:2].tolist(), source='interpolated',
                              track_id=records[b]['track_id'], score=0.75)


def _pre_release(path: list[tuple[int, int]], rows: list[dict], court: dict,
                 fps: float, config: TrackingConfig) -> int:
    """Flag a possible hand-held prefix of a stationary far-end service toss."""
    first = path[0][0]
    if not court['court_trusted'] or first < round(0.25 * fps):
        return 0
    left, right = court['keypoints'][:2]
    width = right[0] - left[0]
    base = (left[1] + right[1]) / 2
    if width <= 0:
        return 0
    points = []
    for t, i in path:
        if t - first > 1.3 * fps or rows[t]['state'] != 'STATIC':
            break
        p = rows[t]['candidates'][i]
        points.append((p['x'], p['y']))
    if len(points) < 6:
        return 0
    x, y = np.array(points).T
    height = (base - y) / width
    if not (left[0] <= x[0] <= right[0] and -0.05 < height[0] < 0.14):
        return 0
    # Require a narrow rising arc and a descent, not just a vertical crossing.
    apex = int(height.argmax())
    if (height[apex] < 0.23 or height[apex] - height[-1] < 0.04
            or path[apex][0] - first < 0.3 * fps
            or np.ptp(x[:apex + 1]) > 0.18 * width):
        return 0
    return int(np.argmax(height >= config.release_height))


def track(rows: list[dict], camera: list[dict], courts: list[dict],
          shape: tuple[int, int], fps: float,
          config: TrackingConfig = TrackingConfig()) -> list[dict]:
    """Track ranked image points with a hard reset at every unsupported edge."""
    if (len(rows) != len(camera) or len(rows) != len(courts)
            or not np.isfinite(fps) or fps <= 0 or min(shape) <= 0):
        raise ValueError('invalid camera sequence or frame rate')
    height, width = shape
    scale = 1280 / width
    results = []
    track_id = 0
    start = 0
    while start < len(rows):
        non_play = rows[start]['state'] == 'NON_PLAY'
        transforms = [np.eye(3)]
        stop = start + 1
        while not non_play and stop < len(rows):
            if (rows[stop]['state'] == 'NON_PLAY'
                    or rows[stop]['shot'] != rows[stop - 1]['shot']):
                break
            matrix = image_transform(camera[stop], (height * scale, 1280))
            if matrix is None:
                break
            transforms.append(matrix)
            stop += 1

        segment = rows[start:stop]
        records = [dict(frame=r['frame'], shot=r['shot'], state=r['state'],
                        position=None, score=0.0, track_id=None, rank=None,
                        source='non_play' if non_play else 'missing') for r in segment]
        if not non_play:
            paths = _paths(segment, courts[start:stop], transforms, scale, fps, config)
            for path in paths:
                held = _pre_release(path, segment, courts[start + path[0][0]],
                                    fps, config)
                for t in range(path[0][0], path[held][0]):
                    records[t]['source'] = 'pre_release'
                path = path[held:]
                track_id += 1
                for t, index in path:
                    p = segment[t]['candidates'][index]
                    records[t].update(position=[p['x'] * scale, p['y'] * scale],
                                      score=1.0, source='observed', rank=index + 1,
                                      track_id=track_id)
                _fill(path, records, transforms, fps, config)
        positions = [r['position'] for r in records]
        for t in range(1, len(records) - 1):
            triple = records[t - 1:t + 2]
            if len({r['track_id'] for r in triple}) != 1 or positions[t] is None:
                continue
            before = transforms[t] @ [*positions[t - 1], 1.0]
            after = np.linalg.solve(transforms[t + 1], [*positions[t + 1], 1.0])
            velocity = (after[:2] - before[:2]) / 2
            records[t]['position'] = positions[t] + config.velocity_offset * velocity
        for record in records:
            if record['position'] is not None:
                x, y = np.array(record['position']) / scale
                if 0 <= x < width and 0 <= y < height:
                    record['position'] = [float(x), float(y)]
                else:
                    record.update(position=None, score=0.0, track_id=None,
                                  rank=None, source='missing')
        results.extend(records)
        start = stop
    return results
