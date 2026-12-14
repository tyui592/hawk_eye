"""Exercise camera motion estimates and offline state transitions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from hawk_eye.cli.analyze_camera import analyze
from hawk_eye.pipelines.camera import (
    CameraConfig,
    classify_segments,
    measure_motion,
    observe_frames,
)


class CourtStub:
    """Return controlled court evidence from sparse checks."""

    def __init__(self, visible=True):
        self.score = 0.34
        self.matrix = np.eye(3) if visible else None

    def __call__(self, image):
        return [], [1] * 14


class CameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(44)
        noise = rng.integers(0, 256, (360, 640), dtype=np.uint8)
        cls.gray = cv2.GaussianBlur(noise, (3, 3), 0)
        cls.config = CameraConfig()

    def classify(self, images, fps=30, visible=True):
        frames = (cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) for im in images)
        rows = observe_frames(frames, fps, CourtStub(visible), self.config)
        return rows, classify_segments(rows, fps, self.config)

    def test_motion_scale_and_zoom(self):
        move = measure_motion(self.gray, np.roll(self.gray, 4, axis=1), self.config)
        self.assertTrue(move.reliable)
        self.assertGreater(move.difference, 25)
        self.assertAlmostEqual(move.dx, 8, delta=0.1)
        self.assertFalse(move.cut)
        matrix = cv2.getRotationMatrix2D((320, 180), 0, 1.02)
        zoom = cv2.warpAffine(self.gray, matrix, (640, 360))
        result = measure_motion(self.gray, zoom, self.config)
        self.assertTrue(result.reliable)
        self.assertAlmostEqual(result.scale, 1.02, delta=0.002)
        self.assertGreater(result.step, 10)

    def test_known_motion_and_shake(self):
        for delta, state in [(0, 'STATIC'), (4, 'STABILIZABLE'), (18, 'DYNAMIC')]:
            with self.subTest(delta=delta):
                frames = [np.roll(self.gray, i * delta, axis=1) for i in range(12)]
                rows, segments = self.classify(frames)
                self.assertEqual(segments, [dict(shot=0, start=0, stop=12, state=state)])
                self.assertTrue(all(r['motion_state'] == state for r in rows))
        frames = [np.roll(self.gray, i % 2 * 3, axis=1) for i in range(12)]
        self.assertEqual(self.classify(frames)[1][0]['state'], 'STABILIZABLE')

    def test_cut_is_exact_and_resets_window(self):
        dark = self.gray // 2
        light = 150 + np.flipud(self.gray) // 3
        rows, segments = self.classify([dark] * 11 + [light] * 13)
        self.assertEqual([r['frame'] for r in rows if r['cut']], [11])
        self.assertIsNotNone(rows[11]['court'])
        self.assertEqual(segments, [
            dict(shot=0, start=0, stop=11, state='STATIC'),
            dict(shot=1, start=11, stop=24, state='STATIC'),
        ])

    def test_motion_changes_without_a_cut(self):
        frames = [self.gray] * 24
        frames.extend(np.roll(self.gray, i * 3, axis=1) for i in range(1, 25))
        frames.extend([frames[-1]] * 24)
        rows, segments = self.classify(frames, fps=20)
        self.assertEqual([s['state'] for s in segments],
                         ['STATIC', 'STABILIZABLE', 'STATIC'])
        self.assertTrue(all(r['shot'] == 0 for r in rows))
        self.assertEqual(sum(s['stop'] - s['start'] for s in segments), len(frames))

    def test_same_speed_at_different_frame_rates(self):
        for fps, displacement in [(30, 4), (60, 2)]:
            frames = [np.roll(self.gray, i * displacement, axis=1) for i in range(14)]
            rows, _ = self.classify(frames, fps=fps)
            self.assertAlmostEqual(rows[0]['step_p90'], 8, delta=0.2)

    def test_slow_foreground_does_not_look_like_a_camera_pan(self):
        def shifted_images(foreground_only):
            for index in range(50):
                transform = np.float32([[1, 0, index * 0.5], [0, 1, 0]])
                moved = cv2.warpAffine(self.gray, transform, (640, 360),
                                       borderMode=cv2.BORDER_REFLECT)
                if foreground_only:
                    image = self.gray.copy()
                    image[140:310, 100:350] = moved[140:310, 100:350]
                    yield image
                else:
                    yield moved

        foreground, _ = self.classify(shifted_images(True), fps=50)
        pan, _ = self.classify(shifted_images(False), fps=50)
        self.assertEqual(foreground[0]['state'], 'STATIC')
        self.assertEqual(pan[0]['state'], 'STABILIZABLE')
        self.assertAlmostEqual(pan[0]['span'], 49, delta=2)

    def test_court_evidence_cannot_cross_a_cut(self):
        detector = CourtStub()
        first = self.gray // 2
        second = 150 + np.flipud(self.gray) // 3

        def images():
            for _ in range(10):
                yield cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
            detector.matrix = None
            for _ in range(10):
                yield cv2.cvtColor(second, cv2.COLOR_GRAY2BGR)

        rows = observe_frames(images(), 30, detector, self.config)
        segments = classify_segments(rows, 30, self.config)
        self.assertEqual([s['state'] for s in segments], ['STATIC', 'UNCERTAIN'])
        self.assertEqual(rows[10]['reason'], 'weak_court_evidence')

    def test_exposure_jump_and_moving_foreground(self):
        dark = self.gray // 2
        self.assertFalse(measure_motion(dark, dark + 75, self.config).cut)
        frames = []
        for x in range(0, 120, 10):
            image = self.gray.copy()
            image[100:190, x:x + 60] = 255
            frames.append(image)
        self.assertEqual(self.classify(frames)[1][0]['state'], 'STATIC')

    def test_low_contrast_cut_and_transition_to_black(self):
        dark = self.gray // 2
        black = np.zeros_like(dark)
        for a, b in [(dark, black), (black, dark), (dark, np.flipud(dark))]:
            self.assertTrue(measure_motion(a, b, self.config).cut)
        self.assertFalse(measure_motion(black, black, self.config).cut)
        fast_pan = np.roll(self.gray, 100, axis=1)
        self.assertFalse(measure_motion(self.gray, fast_pan, self.config).cut)

    def test_weak_geometry_is_distinct_from_camera_motion(self):
        rows, _ = self.classify([self.gray] * 25, fps=10, visible=False)
        self.assertEqual(rows[10]['state'], 'NON_PLAY')
        self.assertEqual(rows[10]['motion_state'], 'STATIC')
        self.assertEqual(self.classify([self.gray] * 9, visible=False)[1][0]['state'],
                         'UNCERTAIN')
        self.assertEqual(self.classify([self.gray])[1][0]['state'], 'UNCERTAIN')
        blank = np.zeros_like(self.gray)
        self.assertEqual(self.classify([blank] * 15)[1][0]['state'], 'UNCERTAIN')

    def test_invalid_inputs(self):
        for fps in (0, -1, float('nan'), float('inf'), 30):
            with self.assertRaises(ValueError):
                self.classify([], fps=fps)

    def test_analysis_and_preview(self):
        with TemporaryDirectory() as folder:
            video = Path(folder) / 'input.mp4'
            out = Path(folder) / 'run'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'),
                                     29.97, (640, 360))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR))
            writer.release()
            with patch('hawk_eye.cli.analyze_camera.ClassicalCourtDetector', CourtStub):
                analyze(video, out, max_frames=8, preview=True)
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertAlmostEqual(manifest['parameters']['fps'], 29.97, places=2)
            self.assertEqual(manifest['summary']['frames'], 8)
            self.assertEqual(manifest['status'], 'complete')
            self.assertEqual(len(json.loads((out / 'frames.json').read_text())), 8)
            self.assertEqual(json.loads((out / 'segments.json').read_text())[0]['stop'], 8)
            capture = cv2.VideoCapture(str(out / 'preview.mp4'))
            self.assertEqual(sum(capture.read()[0] for _ in range(9)), 8)
            capture.release()
            with self.assertRaises(FileExistsError):
                analyze(video, out)


if __name__ == '__main__':
    unittest.main()
