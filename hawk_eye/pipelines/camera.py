"""Measure background motion and classify offline tennis video segments."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from itertools import groupby
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    """Thresholds use a 1280-pixel reference width and 30 Hz motion steps."""

    width: int = 640
    window_seconds: float = 1.0
    stride_seconds: float = 0.25
    court_seconds: float = 1.0
    min_inliers: int = 12
    min_inlier_ratio: float = 0.5
    min_coverage: float = 0.10
    tight_tolerance: float = 0.25
    loose_tolerance: float = 1.5
    cut_difference: float = 24.0
    low_contrast_difference: float = 10.0
    cut_histogram: float = 0.38
    static_step: float = 1.2
    static_span: float = 3.0
    max_step: float = 24.0
    min_court_score: float = 0.20


@dataclass
class Motion:
    """One previous-to-current frame observation in reference pixels."""

    cut: bool = False
    reliable: bool = False
    inliers: int = 0
    inlier_ratio: float = 0.0
    coverage: float = 0.0
    difference: float = 0.0
    histogram: float | None = None
    residual: float | None = None
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    rotation: float = 0.0
    step: float = 0.0


def _estimate_transform(previous: np.ndarray, current: np.ndarray,
                        motion: Motion, config: CameraConfig) -> np.ndarray | None:
    """Require distributed, mutually consistent background tracks."""
    points = cv2.goodFeaturesToTrack(previous, 240, 0.01, 10)
    if points is None or len(points) < config.min_inliers:
        return None
    options = dict(winSize=(21, 21), maxLevel=3)
    tracked, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None,
                                                  **options)
    back, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, tracked, None,
                                                **options)
    good = ((forward[:, 0] == 1) & (backward[:, 0] == 1)
            & (np.linalg.norm((back - points)[:, 0], axis=1) < 1.5))
    if good.sum() < config.min_inliers:
        return None
    # Subpixel player motion can bias a loose fit across many successive frames.
    # Relax the fit only if a tight consensus lacks distributed support.
    for tolerance in (config.tight_tolerance, config.loose_tolerance):
        matrix, mask = cv2.estimateAffinePartial2D(
            points[good], tracked[good], method=cv2.RANSAC,
            ransacReprojThreshold=tolerance
        )
        if matrix is None or not np.isfinite(matrix).all():
            continue
        support = points[good][mask.ravel() == 1]
        motion.inliers = len(support)
        motion.inlier_ratio = len(support) / len(points)
        motion.coverage = cv2.contourArea(cv2.convexHull(support)) / previous.size
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if (len(support) >= config.min_inliers
                and motion.inlier_ratio >= config.min_inlier_ratio
                and motion.coverage >= config.min_coverage and 0.8 <= scale <= 1.25):
            return matrix
    return None


def _is_cut(previous: np.ndarray, current: np.ndarray, motion: Motion,
            config: CameraConfig) -> bool:
    """Check texture continuity even across exposure changes and large pans."""
    if motion.reliable or motion.difference < config.low_contrast_difference:
        return False
    contrasts = [cv2.meanStdDev(image)[1].item() for image in (previous, current)]
    if max(contrasts) < 2:
        return False
    if min(contrasts) < 2:
        # Correlation is undefined for a constant template.
        return motion.difference >= config.cut_difference
    if motion.difference < min(config.cut_difference, max(contrasts) * 0.8):
        return False
    correlation = cv2.matchTemplate(previous, current, cv2.TM_CCOEFF_NORMED).item()
    if correlation >= 0.75:
        return False
    histograms = [cv2.calcHist([image], [0], None, [32], [0, 256])
                  for image in (previous, current)]
    motion.histogram = cv2.compareHist(*histograms, cv2.HISTCMP_BHATTACHARYYA)
    if motion.histogram >= config.cut_histogram:
        return True
    if motion.inlier_ratio >= 0.10 or correlation >= 0.15:
        return False
    # A rapid translation may exceed the optical flow search range.
    _, response = cv2.phaseCorrelate(previous.astype(np.float32),
                                     current.astype(np.float32))
    return response < 0.20


def measure_motion(previous: np.ndarray, current: np.ndarray,
                   config: CameraConfig) -> Motion:
    """Measure motion on equal-size grayscale images, distinguishing cuts from pans."""
    height, width = current.shape
    motion = Motion()
    motion.difference = cv2.mean(cv2.absdiff(previous, current))[0]
    matrix = _estimate_transform(previous, current, motion, config)
    if matrix is not None:
        warped = cv2.warpAffine(previous, matrix, (width, height),
                                borderMode=cv2.BORDER_REPLICATE)
        motion.residual = cv2.mean(cv2.absdiff(warped, current))[0]
        motion.reliable = motion.residual <= max(14.0, motion.difference * 0.70)

    motion.cut = _is_cut(previous, current, motion, config)

    if motion.reliable:
        center = np.array([width / 2, height / 2])
        reference = 1280 / width
        linear = matrix[:, :2]
        shift = linear @ center + matrix[:, 2] - center
        motion.dx, motion.dy = map(float, shift * reference)
        motion.scale = math.hypot(matrix[0, 0], matrix[1, 0])
        motion.rotation = math.atan2(matrix[1, 0], matrix[0, 0])
        # Include zoom and rotation even when the center stays in place.
        motion.step = float(reference * (
            np.linalg.norm(shift) + np.linalg.norm((linear - np.eye(2)) @ center)
        ))
    return motion


def observe_frames(frames: Iterable[np.ndarray], fps: float, detector: Callable,
                   config: CameraConfig) -> list[dict]:
    """Decode once, retaining only compact motion records and sparse court checks."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be positive and finite')
    previous = None
    rows = []
    shot = 0
    next_check = 0
    for index, frame in enumerate(frames):
        height, width = frame.shape[:2]
        size = config.width, max(1, round(height * config.width / width))
        gray = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        motion = Motion()
        if previous is not None:
            if previous.shape != gray.shape:
                motion.cut = True
            else:
                motion = measure_motion(previous, gray, config)
        shot += int(motion.cut)
        row = dict(frame=index, shot=shot, **asdict(motion),
                   brightness=cv2.mean(gray)[0],
                   sharpness=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                   court=None)
        if index >= next_check or motion.cut:
            _, visible = detector(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            valid = (detector.matrix is not None and np.isfinite(detector.matrix).all()
                     and math.isfinite(detector.score))
            row['court'] = dict(score=float(detector.score) if valid else None,
                                visible=int(sum(visible)) if valid else 0)
            next_check = index + max(1, round(config.court_seconds * fps))
        rows.append(row)
        previous = gray
    if not rows:
        raise ValueError('no frames decoded')
    return rows


def _motion_window(pairs: list[dict], fps: float, config: CameraConfig) -> dict:
    """Measure peak drift within the window, including out-and-back shake."""
    valid = [row for row in pairs if row['reliable']]
    fraction = len(valid) / max(1, len(pairs))
    step = span = zoom = 0.0
    if valid:
        step = float(np.percentile([r['step'] for r in valid], 90)) * fps / 30
        path = np.cumsum([[0.0, 0.0]] + [[r['dx'], r['dy']] for r in valid], axis=0)
        scales = np.cumprod([1.0] + [r['scale'] for r in valid])
        angles = np.cumsum([0.0] + [r['rotation'] for r in valid])
        zoom = float(np.ptp(scales))
        span = float(np.linalg.norm(np.ptp(path, axis=0))
                     + 640 * (zoom + np.ptp(angles)))

    if len(pairs) < max(2, round(fps * 0.15)):
        state = 'UNCERTAIN'
    elif fraction < 0.70:
        # Lost tracks alone cannot distinguish a blank image from rapid motion.
        changed = sum(r['difference'] >= 18 for r in pairs) / len(pairs)
        state = 'DYNAMIC' if changed >= 0.50 else 'UNCERTAIN'
    elif step > config.max_step:
        state = 'DYNAMIC'
    elif step <= config.static_step and span <= config.static_span:
        state = 'STATIC'
    else:
        state = 'STABILIZABLE'
    return dict(motion_state=state, reliable_fraction=fraction,
                step_p90=step, span=span, zoom_span=zoom)


def classify_segments(rows: list[dict], fps: float,
                      config: CameraConfig) -> list[dict]:
    """Classify overlapping windows and merge adjacent decisions within a shot."""
    segments = []
    for shot, group in groupby(rows, key=lambda row: row['shot']):
        scene = list(group)
        start = scene[0]['frame']
        stop = start + len(scene)
        checks = [r['frame'] for r in scene if r['court'] is not None]
        radius = fps * config.court_seconds * 1.5
        stride = max(1, round(fps * config.stride_seconds))
        window = max(stride, round(fps * config.window_seconds))
        windows = []
        for left in range(start, stop, stride):
            right = min(stop, left + stride)
            center = (left + right - 1) // 2
            lo = max(start, min(center - window // 2, stop - window))
            hi = min(stop, lo + window)
            # The first pair would include a frame outside the window.
            metrics = _motion_window(rows[lo + 1:hi], fps, config)
            windows.append((left, right, center, metrics))
        states = [metrics['motion_state'] for _, _, _, metrics in windows]
        for i, (left, right, center, metrics) in enumerate(windows):
            # Reject an isolated flip between two otherwise stable modes.
            if (0 < i < len(states) - 1 and states[i - 1] == states[i + 1]
                    and {states[i - 1], states[i]} == {'STATIC', 'STABILIZABLE'}):
                metrics['motion_state'] = states[i - 1]
            state = metrics['motion_state']
            first = bisect_left(checks, center - radius)
            last = bisect_right(checks, center + radius)
            nearby = [rows[j]['court'] for j in checks[first:last]]
            supported = any(c['visible'] >= 4 and c['score'] is not None
                            and c['score'] >= config.min_court_score for c in nearby)
            if supported:
                reason = 'court_evidence'
            elif (len(nearby) >= 2 and all(c['visible'] < 4 for c in nearby)
                  and metrics['reliable_fraction'] >= 0.7):
                state, reason = 'NON_PLAY', 'repeated_missing_court'
            else:
                state, reason = 'UNCERTAIN', 'weak_court_evidence'
            for index in range(left, right):
                rows[index].update(metrics, state=state, reason=reason)
            if (segments and segments[-1]['shot'] == shot
                    and segments[-1]['state'] == state):
                segments[-1]['stop'] = right
            else:
                segments.append(dict(shot=shot, start=left, stop=right, state=state))
    return segments
