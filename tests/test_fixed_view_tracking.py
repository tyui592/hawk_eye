"""Protect distant-ball selection and explicit weak-court semantics."""

import unittest
import numpy as np

from hawk_eye.models.ball_detector.classical import ClassicalBallTracker
from hawk_eye.pipelines.court_gate import CourtGate


class FixedViewTrackingTest(unittest.TestCase):
    def test_distant_slow_ball_survives_fast_low_quality_clutter(self):
        candidates = [np.array([[100 + 1.5 * t, 100, 200, 4, 100],
                                [400 + 4 * t, 300, 200, 4, 20]], dtype=float)
                      for t in range(12)]
        legacy, _ = ClassicalBallTracker().track(candidates)
        self.assertTrue(all(p is not None and p[1] == 300 for p in legacy))
        tracker = ClassicalBallTracker(track_scoring='quality', min_track_speed=0, chain=True, velocity_offset=0)
        positions, _ = tracker.track(candidates)
        np.testing.assert_allclose(positions, [[100 + 1.5 * t, 100] for t in range(12)])

    def test_chain_does_not_mix_simultaneous_incompatible_paths(self):
        tracker = ClassicalBallTracker(track_scoring='quality', min_track_speed=0, chain=True)
        strong = {t: (100 + t, 100, 100) for t in range(8)}
        weak = {t: (500 + t, 300, 10) for t in range(8)}
        selected = tracker._chain([(800, strong), (80, weak)])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0][1], strong)

    def gate(self, policy, matrix, score=.34, count=14):
        class Detector:
            def __init__(self):
                self.matrix, self.score = matrix, score

            def __call__(self, frame):
                return [[0, 0]] * 14, [1] * count + [0] * (14 - count)

        gate = CourtGate(policy=policy)
        gate.detector = Detector()
        return gate([np.zeros((72, 128, 3), dtype=np.uint8)])[0]

    def test_weak_court_fallback_is_explicit_and_never_trusted(self):
        strict = self.gate('strict-v1', np.eye(3))
        fixed = self.gate('fixed-view-v1', np.eye(3))
        self.assertFalse(strict['active'])
        self.assertTrue(fixed['active'])
        self.assertFalse(fixed['court_trusted'])
        self.assertEqual(fixed['reason'], 'weak_court_evidence')

    def test_missing_or_invalid_geometry_does_not_enable_fallback(self):
        for matrix, score, count in [(None, .9, 14), (np.full((3, 3), np.nan), .9, 14),
                                     (np.eye(3), float('nan'), 14), (np.eye(3), .9, 3)]:
            record = self.gate('fixed-view-v1', matrix, score, count)
            self.assertFalse(record['active'])
            self.assertFalse(record['court_trusted'])


if __name__ == '__main__':
    unittest.main()
