"""Fit and validate court-to-image transforms within camera segments."""

from collections.abc import Callable
from dataclasses import dataclass
import math

import cv2
import numpy as np

from hawk_eye.models.court_detector.classical import (
    ClassicalCourtDetector,
    MODEL_KEYPOINTS,
    MODEL_SEGMENTS,
    Y_BOTTOM,
    project,
)
from hawk_eye.pipelines.camera import CameraConfig, measure_motion


@dataclass(frozen=True)
class CourtConfig:
    """Calibration settings in reference pixels at 1280px width."""

    background_samples: int = 31
    max_drift: float = 3.0
    check_interval: float = 0.5
    dynamic_interval: float = 0.2
    min_support: float = 0.55
    min_line: float = 0.40
    min_visible: int = 6
    max_transfer: float = 0.6


@dataclass
class Fit:
    """One validated transform and its image evidence."""

    matrix: np.ndarray
    score: float
    source: str
    horizontal: int
    vertical: int


def image_transform(row: dict, shape: tuple[int, int]) -> np.ndarray | None:
    """Rebuild the previous-to-current similarity about the image center."""
    if row['cut'] or not row['reliable']:
        return None
    h, w = shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -math.degrees(row['rotation']),
                                     row['scale'])
    matrix[:, 2] += np.array([row['dx'], row['dy']]) * w / 1280
    if not np.isfinite(matrix).all() or not 0.8 <= row['scale'] <= 1.25:
        return None
    return np.vstack([matrix, [0, 0, 1]])


def line_support(gray: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Measure bright ridges normal to each painted line on a common scale."""
    height, width = gray.shape
    ends = project(matrix, np.reshape(MODEL_SEGMENTS, (-1, 2)))[0].reshape(-1, 2, 2)
    vectors = ends[:, 1] - ends[:, 0]
    normals = vectors[:, ::-1] * [-1, 1]
    normals /= np.maximum(1e-6, np.linalg.norm(normals, axis=1, keepdims=True))
    centers = ends[:, :1] + vectors[:, None] * np.linspace(.04, .96, 64)[None, :, None]
    offsets = np.arange(-9, 10) * (width / 1280)
    coords = centers[:, :, None] + normals[:, None, None] * offsets[None, :, None]
    samples = cv2.remap(gray, coords.reshape(-1, 19, 2).astype(np.float32), None,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    samples = samples.reshape(len(ends), 64, 19).astype(np.float32)
    peak = samples[:, :, 7:12]
    sides = np.maximum(samples[:, :, :5], samples[:, :, 14:])
    contrast = peak - sides
    x, y = centers.transpose(2, 0, 1)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    # Isolated bright pixels occur at random offsets in textured regions.
    # Require a coherent ridge along a segment, giving its center more weight.
    count = np.maximum(32, inside.sum(axis=1))
    profile = (np.clip(contrast, -30, 30) * inside[:, :, None]).sum(axis=1)
    coherent = profile.max(axis=1) / count >= 3
    weights = np.array([0.7, 0.9, 1.0, 0.9, 0.7])
    hits = ((contrast >= 10) * weights).max(axis=2)
    return coherent * (hits * inside).sum(axis=1) / count


def fit_keypoints(points: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """Estimate a robust transform from confident Hourglass peaks."""
    valid = (scores > 0.5) & np.isfinite(points).all(axis=1) & np.isfinite(scores)
    if valid.sum() < 4:
        return None
    return cv2.findHomography(MODEL_KEYPOINTS[valid], points[valid], cv2.RANSAC, 5.0)[0]


class CourtCalibrator:
    """Use the same geometric and line checks for every proposal source."""

    def __init__(self, config: CourtConfig, fallback: Callable | None = None):
        self.config = config
        self.base = ClassicalCourtDetector()
        self.faint = ClassicalCourtDetector(line_tau=(12, 7), line_rel_contrast=0.07)
        self.fallback = fallback

    def validate(self, gray: np.ndarray, matrix: np.ndarray | None,
                 source: str) -> Fit | None:
        """Reject weak, degenerate or poorly distributed line evidence."""
        if (matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or abs(matrix[2, 2]) < 1e-10):
            return None
        matrix = matrix / matrix[2, 2]
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            if not self.base.plausible(matrix[None], gray.shape)[0]:
                return None
        points, _ = project(matrix, MODEL_KEYPOINTS)
        h, w = gray.shape
        visible = ((points >= 0) & (points < [w, h])).all(axis=1)
        if visible.sum() < self.config.min_visible:
            return None
        support = line_support(gray, matrix)
        good = support >= self.config.min_line
        horizontal, vertical = int(good[:4].sum()), int(good[4:].sum())
        # At a low viewing angle the net can overlap both far court markings.
        ratio = np.linalg.norm(points[3] - points[2]) / np.linalg.norm(points[1] - points[0])
        if ratio > 2.5:
            if not (good[1] and good[3] and good[8]):
                return None
            score = float((2 * support[1] + 2 * support[3] + support[4:].sum()) / 9)
        else:
            score = float(support.mean())
        if score < self.config.min_support or horizontal < 2 or vertical < 3:
            return None
        return Fit(matrix, score, source, horizontal, vertical)

    def search(self, rgb: np.ndarray, prior: np.ndarray | None = None,
               force: bool = False) -> Fit | None:
        """Refit a transferred hypothesis and redetect if necessary."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        proposals = []
        if prior is not None:
            initial = self.validate(gray, prior, 'propagated')
            if initial:
                proposals.append(initial)
            mask = self.base.detect_line_pixels(rgb)
            ys, xs = np.nonzero(mask)
            refined = self.base.refine(prior, np.column_stack([xs, ys]), gray.shape)
            fitted = self.validate(gray, refined, 'refined')
            if fitted:
                proposals.append(fitted)
            if proposals and not force:
                return max(proposals, key=lambda fit: fit.score)

        self.base(rgb)
        classic = self.validate(gray, self.base.matrix, 'classical')
        if classic and self.base.score >= 0.5:
            proposals.append(classic)
        if not classic or self.base.score < 0.5:
            self.faint(rgb)
            if self.faint.matrix is not None and self.faint.score >= 0.5:
                # Keep the near baseline and longitudinal lines fixed. A net tape
                # mistaken for a far service line biases the fitted depth.
                for scale in np.linspace(0.8, 1.2, 41):
                    stretch = np.array([[1, 0, 0], [0, scale, Y_BOTTOM * (1 - scale)],
                                        [0, 0, 1]])
                    candidate = self.faint.matrix @ stretch
                    fit = self.validate(gray, candidate, 'faint')
                    if fit:
                        proposals.append(fit)
        if self.fallback is not None and (force or not classic or self.base.score < 0.5):
            learned = self.validate(gray, self.fallback(rgb), 'hourglass')
            if learned:
                proposals.append(learned)
        return max(proposals, key=lambda fit: fit.score, default=None)

    def static_fit(self, images: list[np.ndarray]) -> tuple[Fit | None, str]:
        """Check against a fixed reference before sharing a temporal median fit."""
        if len(images) < 3:
            return None, 'short'
        camera = CameraConfig()
        h, w = images[0].shape[:2]
        size = (camera.width, round(h * camera.width / w))
        reference = None
        for image in images:
            gray = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_RGB2GRAY)
            if reference is None:
                reference = gray
                continue
            motion = measure_motion(reference, gray, camera)
            if not motion.reliable or motion.step > self.config.max_drift:
                return None, 'drift'
        background = np.median(np.stack(images), axis=0, overwrite_input=True).astype('uint8')
        checks = [images[0], images[len(images) // 2], images[-1]]
        grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in checks]
        candidates = []
        for index, image in enumerate([background, *checks]):
            fit = self.search(image)
            if fit is None:
                continue
            label = 'median' if index == 0 else 'sample'
            verified = [self.validate(gray, fit.matrix, fit.source) for gray in grays]
            if all(verified):
                score = float(np.mean([f.score for f in verified]))
                candidates.append((score, fit, label))
        if not candidates:
            return None, 'no_consensus'
        _, best, label = max(candidates, key=lambda item: item[0])
        return best, label


def transfer(matrix: np.ndarray, start: int, end: int, rows: list[dict],
             shape: tuple[int, int]) -> np.ndarray | None:
    """Propagate in either direction without crossing an unsupported transition."""
    result = matrix
    for i in range(start + 1, end + 1):
        transform = image_transform(rows[i], shape)
        if transform is None:
            return None
        result = transform @ result
    for i in range(start, end, -1):
        transform = image_transform(rows[i], shape)
        if transform is None:
            return None
        result = np.linalg.solve(transform, result)
    return result


def sample_indices(rows: list[dict], fps: float, config: CourtConfig) -> list[int]:
    """Select local frame indices for a single, bounded analysis block."""
    state = rows[0]['state']
    if state == 'NON_PLAY':
        return []
    if state == 'STATIC':
        count = min(len(rows), config.background_samples)
        return np.linspace(0, len(rows) - 1, count, dtype=int).tolist()
    interval = config.dynamic_interval if state == 'DYNAMIC' else config.check_interval
    indices = set(range(0, len(rows), max(1, round(interval * fps))))
    indices.add(len(rows) - 1)
    if state in ('STABILIZABLE', 'DYNAMIC'):
        indices.update(i for i, r in enumerate(rows) if not r['reliable'])
    return sorted(indices)


def plan_block(rows: list[dict], images: dict[int, np.ndarray], fps: float,
               calibrator: CourtCalibrator) -> tuple[list, dict]:
    """Build per-frame hypotheses from a median or bidirectional anchors."""
    state = rows[0]['state']
    if any(r['shot'] != rows[0]['shot'] or r['state'] != state for r in rows):
        raise ValueError('mixed camera segment')
    info = dict(start=rows[0]['frame'], stop=rows[-1]['frame'] + 1, state=state,
                route='skip', samples=len(images), anchors=[])
    proposals = [[] for _ in rows]
    if not images:
        return proposals, info
    config = calibrator.config
    if state == 'STATIC':
        fit, reason = calibrator.static_fit(list(images.values()))
        info['background'] = reason
        if fit is not None:
            info.update(route='shared', source=fit.source)
            return [[(fit.matrix, 'static_' + fit.source)] for _ in rows], info

    info['route'] = 'tracking'
    previous = None
    limit = max(1, round(config.max_transfer * fps))
    for index, rgb in images.items():
        shape = rgb.shape[:2]
        prior = None
        if previous is not None and index - previous[0] <= limit:
            prior = transfer(previous[1], previous[0], index, rows, shape)
        fit = calibrator.search(rgb, prior, force=state in ('DYNAMIC', 'UNCERTAIN'))
        if fit is None:
            previous = None
            continue
        previous = index, fit.matrix
        info['anchors'].append(dict(frame=rows[index]['frame'], source=fit.source,
                                    score=fit.score))
        proposals[index].append((fit.matrix, fit.source))
        for direction, name in ((1, 'forward'), (-1, 'backward')):
            matrix = fit.matrix
            for distance in range(1, limit + 1):
                target = index + direction * distance
                if not 0 <= target < len(rows):
                    break
                matrix = transfer(matrix, target - direction, target, rows, shape)
                if matrix is None:
                    break
                proposals[target].append((matrix, name))
                if target in images:
                    break
    return proposals, info


def select_frame(gray: np.ndarray, row: dict, proposals: list,
                 calibrator: CourtCalibrator) -> dict:
    """Keep only a transform verified against this frame's painted lines."""
    record = dict(frame=row['frame'], shot=row['shot'], state=row['state'],
                  court_trusted=False, homography=None, keypoints=None, support=None,
                  source=None, reason='non_play' if row['state'] == 'NON_PLAY'
                  else 'no_anchor')
    if not proposals:
        return record
    fits = [calibrator.validate(gray, matrix, source) for matrix, source in proposals]
    best = max((fit for fit in fits if fit), key=lambda fit: fit.score, default=None)
    if best is None:
        record['reason'] = 'weak_lines'
        return record
    points, _ = project(best.matrix, MODEL_KEYPOINTS)
    record.update(court_trusted=True, homography=best.matrix.tolist(),
                  keypoints=points.tolist(), support=best.score, source=best.source,
                  horizontal=best.horizontal, vertical=best.vertical, reason='verified')
    return record
