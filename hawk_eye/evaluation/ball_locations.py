"""Distinguish misplaced predictions from missing ball observations."""

import math
from collections import Counter

PROTOCOL = {
    'id': 'ball-location-v1', 'score_threshold': 0.5,
    'distance_px_at_reference_width': 7, 'reference_width': 1280,
    'distance_operator': '<', 'rate_denominator': 'all_reviewed_frames',
}


def frame_outcome(position, score, gt, width=1280, reviewed=True):
    """Classify a reviewed frame using resolution-normalized pixel distance."""
    if not reviewed:
        return 'unreviewed'
    if not math.isfinite(width) or width <= 0:
        raise ValueError('width must be positive')
    detected = (position is not None and math.isfinite(score) and score > 0.5
                and len(position) == 2 and all(math.isfinite(v) for v in position))
    if gt is None:
        return 'false_presence' if detected else 'correct_absence'
    if not detected:
        return 'miss'
    distance = math.hypot(position[0] - gt[0], position[1] - gt[1]) * 1280 / width
    return 'correct' if distance < 7 else 'wrong_location'


def summarize_outcomes(outcomes):
    """Use a common denominator and retain all error categories."""
    counts = Counter(outcomes)
    allowed = {'correct', 'wrong_location', 'false_presence', 'miss', 'correct_absence', 'unreviewed'}
    if set(counts) - allowed:
        raise ValueError('unknown frame outcome')
    counts = {key: counts[key] for key in sorted(allowed)}
    n = sum(counts.values()) - counts['unreviewed']
    wrong = counts['wrong_location'] + counts['false_presence']
    return dict(counts=counts, reviewed_frames=n,
                correct_rate=counts['correct'] / n if n else None,
                wrong_rate=wrong / n if n else None,
                miss_rate=counts['miss'] / n if n else None,
                correct_absence_rate=counts['correct_absence'] / n if n else None)


def improvement(baseline, candidate):
    """Apply the agreed target only to a nonzero measured baseline."""
    if baseline['wrong_rate'] is None or baseline['wrong_rate'] == 0:
        return {'measurable': False, 'passed': None, 'reason': 'baseline has no measured wrong predictions'}
    reduction = 1 - candidate['wrong_rate'] / baseline['wrong_rate']
    miss_increase = candidate['miss_rate'] - baseline['miss_rate']
    return {'measurable': True, 'wrong_rate_relative_reduction': reduction,
            'miss_rate_increase_pp': miss_increase * 100,
            'passed': reduction >= 0.30 - 1e-12 and miss_increase <= 0.03 + 1e-12}
