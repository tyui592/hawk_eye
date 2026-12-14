"""Rank image-space ball observations before trajectory selection."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import cv2
import numpy as np

from hawk_eye.models.ball_detector.classical import ClassicalBallTracker
from hawk_eye.pipelines.adaptive_court import transfer


@dataclass(frozen=True)
class CandidateConfig:
    """Distances use a 1280-pixel reference width."""

    top_k: int = 10
    merge_radius: float = 5.0
    wide_seconds: float = 0.10
    heatmap_floor: float = 0.10
    yellow_threshold: int = 24
    min_quality: float = 0.020
    single_floor: float = 0.24
    agreement_floor: float = 0.14


@dataclass(frozen=True)
class Proposal:
    """One observation before spatial suppression."""

    x: float
    y: float
    score: float
    source: str


def heatmap_peaks(heatmap: np.ndarray, shape: tuple[int, int],
                  config: CandidateConfig) -> list[Proposal]:
    """Keep distinct local peaks of the last sigmoid heatmap."""
    values = np.asarray(heatmap, dtype=np.float32)
    if (values.ndim != 2 or not values.size or not np.isfinite(values).all()
            or values.min() < 0 or values.max() > 1):
        raise ValueError('expected a finite 2D ball heatmap')
    maxima = cv2.dilate(values, np.ones((3, 3), np.uint8))
    mask = (values == maxima) & (values >= config.heatmap_floor)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8))
    scores = np.zeros(count)
    np.maximum.at(scores, labels[mask], values[mask])
    peaks = []
    for stat, (x, y), score in zip(stats[1:], centers[1:], scores[1:]):
        # Ignore flat, unlocalized regions (including a uniform heatmap).
        if stat[cv2.CC_STAT_AREA] > 9 or stat[cv2.CC_STAT_AREA] == values.size:
            continue
        peaks.append(Proposal(x * shape[1] / values.shape[1],
                              y * shape[0] / values.shape[0], score, 'hourglass'))
    return sorted(peaks, key=lambda p: -p.score)[:max(10, config.top_k)]


def yellow_spots(frame: np.ndarray, gray: np.ndarray, change: np.ndarray | None,
                 config: CandidateConfig) -> list[Proposal]:
    """Find compact bright yellow spots even without a usable motion pair."""
    b, g, r = cv2.split(frame)
    yellow = cv2.subtract(cv2.min(g, r), b)
    kernel = np.ones((15, 15), np.uint8)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    mask = (yellow > config.yellow_threshold) & (g > 120) & (contrast > 12)
    if change is not None:
        mask &= change > 12
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    keep = np.flatnonzero((stats[:, 4] >= 3) & (stats[:, 4] <= 180)
                          & (stats[:, 2] <= 24) & (stats[:, 3] <= 24))
    if not len(keep):
        return []
    ys, xs = np.nonzero(mask)
    response = yellow[ys, xs].astype(float) * contrast[ys, xs]
    peak = np.zeros(len(stats))
    np.maximum.at(peak, labels[ys, xs], response)
    indices = keep[np.argsort(-peak[keep])[:max(10, config.top_k)]]
    return [Proposal(*centers[i], 0.30 * peak[i] / (peak[i] + 3000), 'yellow')
            for i in indices if i != 0]


def fuse(proposals: list[Proposal], court: np.ndarray | None,
         config: CandidateConfig) -> list[dict]:
    """Merge close observations, preserving the strongest location and evidence."""
    groups = []
    for proposal in sorted(proposals, key=lambda p: -p.score):
        if proposal.score < config.min_quality:
            continue
        for anchor, sources in groups:
            distance = math.hypot(anchor.x - proposal.x, anchor.y - proposal.y)
            if distance <= config.merge_radius:
                sources.setdefault(proposal.source, proposal.score)
                break
        else:
            groups.append((proposal, {proposal.source: proposal.score}))

    ranked = []
    if court is not None:
        lower, upper = court.min(axis=0), court.max(axis=0)
        margin = np.maximum((upper - lower) * [0.22, 0.55], [80, 100])
    for anchor, sources in groups:
        # The two temporal windows are correlated. Agreement is only a bonus.
        bonus = 0.35 * (sum(sources.values()) - anchor.score)
        score = anchor.score + (1 - anchor.score) * bonus
        if court is not None:
            xy = np.array([anchor.x, anchor.y])
            if np.any(xy < lower - margin) or np.any(xy > upper + margin):
                score *= 0.65
        ranked.append(dict(x=anchor.x, y=anchor.y, score=score, sources=sources))
    return sorted(ranked, key=lambda c: -c['score'])


def reference(gray: dict[int, np.ndarray], rows: list[dict], index: int,
              offset: int) -> np.ndarray | None:
    """Bring a neighbor into the current camera view without crossing a cut."""
    other = index + offset
    if other not in gray or rows[other]['shot'] != rows[index]['shot']:
        return None
    start, stop = sorted((index, other))
    segment = rows[start:stop + 1]
    if any(r['state'] == 'NON_PLAY' for r in segment):
        return None
    if any(r['cut'] or not r['reliable'] for r in segment[1:]):
        return None
    if all(r['state'] == 'STATIC' for r in segment):
        return gray[other]
    h, w = gray[index].shape
    transform = transfer(np.eye(3), other, index, rows, (h, w))
    if transform is None:
        return None
    # White padding cannot create a positive signed difference at the border.
    return cv2.warpAffine(gray[other], transform[:2], (w, h), borderValue=255)


def motion_proposals(
    gray: dict[int, np.ndarray], rows: list[dict], index: int,
    gap: int, tracker: ClassicalBallTracker,
) -> tuple[list[Proposal], np.ndarray | None]:
    """Compare adjacent frames and a wider time window for slow balls."""
    proposals = []
    change = None
    current = gray[index]
    for distance, name in [(1, 'near'), (gap, 'wide')]:
        left = reference(gray, rows, index, -distance)
        right = reference(gray, rows, index, distance)
        if left is None and right is None:
            continue
        weight = 1.0 if name == 'near' else 0.9
        if left is None or right is None:
            weight *= 0.65
            left = right if left is None else left
            right = left
        change = cv2.subtract(current, cv2.max(left, right))
        spots = tracker.detect_candidates(left, current, right)
        for x, y, peak, area, quality in spots:
            # Favor a bright center surrounded by a darker patch. This retains
            # observations near players where the isolation score collapses.
            col, line = round(x), round(y)
            patch = current[max(0, line - 9):line + 10, max(0, col - 9):col + 10]
            contrast = max(0, float(current[line, col]) - patch.mean())
            compact = min(1, area / 12, 70 / area)
            evidence = quality + 0.12 * compact * min(contrast, peak)
            score = weight * evidence / (evidence + 45)
            proposals.append(Proposal(x, y, score, name))
    return proposals, change


def observe(image: np.ndarray, gray: dict[int, np.ndarray], rows: list[dict],
            index: int, court: dict, gap: int, tracker: ClassicalBallTracker,
            config: CandidateConfig, heatmap: np.ndarray | None) -> list[dict]:
    """Gather observations at a common resolution before temporal ranking."""
    if rows[index]['state'] == 'NON_PLAY':
        return []
    shape = gray[index].shape
    proposals, change = motion_proposals(gray, rows, index, gap, tracker)
    resized = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
    proposals += yellow_spots(resized, gray[index], change, config)
    if heatmap is not None:
        proposals += heatmap_peaks(heatmap, shape, config)
    points = None
    if court['court_trusted']:
        points = np.asarray(court['keypoints']) * (
            np.array(shape[::-1]) / image.shape[1::-1])
    return fuse(proposals, points, config)


def temporal_support(before: list[dict], current: list[dict], after: list[dict],
                     fps: float) -> np.ndarray:
    """Reward short, consistent displacements without choosing a trajectory."""
    if not before or not current or not after:
        return np.zeros(len(current))
    a, b, c = [np.array([[p['x'], p['y'], p['score']] for p in group])
               for group in (before, current, after)]
    left = b[None, :, :2] - a[:, None, :2]
    right = c[None, :, :2] - b[:, None, :2]
    error = np.linalg.norm(left[:, :, None] - right[None, :, :], axis=3)
    valid = []
    for delta in (left, right):
        step = np.linalg.norm(delta, axis=2) * fps / 30
        valid.append((step > 4) & (step < 85))
    quality = np.sqrt(a[:, None, 2] * c[None, :, 2])
    support = np.maximum(0, 1 - error / 7) * quality[:, None, :]
    support *= valid[0][:, :, None] & valid[1][None, :, :]
    return support.max(axis=(0, 2))


def rank(current: list[dict], support: np.ndarray, config: CandidateConfig,
         shape: tuple[int, int]) -> list[dict]:
    """Apply an evidence floor and convert retained peaks to source pixels."""
    height, width = shape
    ranked = []
    for point, strength in zip(current, support, strict=True):
        score = point['score'] + (1 - point['score']) * 0.7 * strength
        floor = (config.agreement_floor if len(point['sources']) > 1
                 else config.single_floor)
        if score >= floor:
            ranked.append(dict(point, score=score, support=strength,
                               x=point['x'] * width / 1280,
                               y=point['y'] * height / round(height * 1280 / width)))
    return sorted(ranked, key=lambda p: -p['score'])[:config.top_k]


def generate(frames: Iterable[np.ndarray], rows: list[dict], courts: list[dict],
             fps: float, config: CandidateConfig,
             predict: Callable[[list[np.ndarray]], np.ndarray] | None = None,
             num_seq: int = 1, workers: int = 2) -> Iterator[tuple[np.ndarray, dict]]:
    """Read a bounded window and return ranked candidates in original pixels."""
    if (len(courts) != len(rows) or num_seq < 1 or config.top_k < 1
            or not math.isfinite(fps) or fps <= 0 or workers < 1):
        raise ValueError('invalid frame count or candidate configuration')
    gap = max(2, min(8, round(fps * config.wide_seconds)))
    tracker = ClassicalBallTracker(top_k=max(config.top_k, 16))
    stream = iter(frames)
    raw, gray = {}, {}
    pending = deque()
    before = []
    next_index = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(rows):
            while next_index < min(i + gap + 1, len(rows)):
                image = next(stream, None)
                if image is None:
                    raise ValueError('video shorter than camera run')
                h, w = image.shape[:2]
                size = (1280, round(h * 1280 / w))
                raw[next_index] = image
                gray[next_index] = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                              size, interpolation=cv2.INTER_AREA)
                next_index += 1
            heatmap = None
            start = i + 1 - num_seq
            if predict is not None and start >= 0 and all(
                    r['shot'] == row['shot'] and r['state'] != 'NON_PLAY'
                    for r in rows[start:i + 1]):
                heatmap = predict([raw[t] for t in range(start, i + 1)])
            job = pool.submit(observe, raw[i], gray.copy(), rows, i, courts[i],
                              gap, tracker, config, heatmap)
            pending.append((i, raw[i], job))
            gray.pop(i - gap, None)
            raw.pop(i + 1 - num_seq, None)
            while pending and (len(pending) > workers or i == len(rows) - 1):
                t, frame, job = pending.popleft()
                current = job.result()
                # A constant image velocity is meaningful only in a fixed view.
                neighbors = rows[t - 1:t + 2]
                after = []
                if (t > 0 and pending
                        and rows[t]['reliable'] and rows[t + 1]['reliable']
                        and all(r['shot'] == rows[t]['shot'] and r['state'] == 'STATIC'
                                for r in neighbors)):
                    after = pending[0][2].result()
                support = temporal_support(before, current, after, fps)
                candidates = rank(current, support, config, frame.shape[:2])
                yield frame, dict(frame=t, shot=rows[t]['shot'], state=rows[t]['state'],
                                  court_trusted=courts[t]['court_trusted'],
                                  candidates=candidates)
                before = current
