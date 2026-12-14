"""Verify video court geometry, temporal isolation and confidence handling."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from hawk_eye.cli.calibrate_court import blocks, calibrate, load_camera
from hawk_eye.experiments.outputs import file_identity
from hawk_eye.models.court_detector.classical import MODEL_KEYPOINTS, MODEL_SEGMENTS, project
from hawk_eye.pipelines.adaptive_court import (
    CourtCalibrator,
    CourtConfig,
    fit_keypoints,
    plan_block,
    select_frame,
    transfer,
)


def camera_row(index, state='STABILIZABLE', dx=2):
    return dict(frame=index, state=state, shot=0, cut=False, reliable=index > 0,
                dx=dx, dy=0, scale=1.0, rotation=0.0)


def court_image(matrix):
    image = np.full((720, 1280, 3), (30, 90, 120), np.uint8)
    for segment in MODEL_SEGMENTS:
        a, b = project(matrix, np.array(segment))[0].round().astype(int)
        cv2.line(image, a, b, (250, 250, 250), 3)
    return image


class AdaptiveCourtTest(unittest.TestCase):
    def setUp(self):
        self.config = CourtConfig()
        self.model = CourtCalibrator(self.config)
        corners = [[395, 175], [885, 175], [200, 600], [1080, 600]]
        self.matrix = cv2.getPerspectiveTransform(
            MODEL_KEYPOINTS[:4].astype(np.float32), np.float32(corners)
        )
        self.rgb = court_image(self.matrix)
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)

    def test_validate_geometry_and_evidence(self):
        fit = self.model.validate(self.gray, self.matrix, 'test')
        self.assertGreater(fit.score, 0.95)
        self.assertEqual((fit.horizontal, fit.vertical), (4, 5))
        for bad in (None, np.zeros((3, 3)), np.full((3, 3), np.nan), np.eye(3)):
            self.assertIsNone(self.model.validate(self.gray, bad, 'test'))
        no_lines = np.zeros_like(self.gray)
        row = select_frame(no_lines, camera_row(0), [(self.matrix, 'test')], self.model)
        self.assertFalse(row['court_trusted'])
        self.assertIsNone(row['homography'])
        self.assertIsNone(row['keypoints'])
        self.assertEqual(row['reason'], 'weak_lines')

    def test_dl_proposals_are_filtered_and_rescored(self):
        points = project(self.matrix, MODEL_KEYPOINTS)[0]
        scores = np.ones(14)
        points[0] += 200
        scores[0] = 0.5
        hypothesis = fit_keypoints(points, scores)
        np.testing.assert_allclose(hypothesis, self.matrix, atol=1e-4)
        self.assertIsNone(fit_keypoints(points, np.zeros(14)))
        self.model.base = Mock(wraps=self.model.base, matrix=None, score=0)
        self.model.faint = Mock(matrix=None, score=0)
        self.model.fallback = Mock(return_value=hypothesis)
        self.assertEqual(self.model.search(self.rgb).source, 'hourglass')
        self.assertIsNone(self.model.search(np.zeros_like(self.rgb)))

    def test_bright_noise_cannot_validate_a_plausible_prior(self):
        rng = np.random.default_rng(45)
        for sigma in (20, 30):
            for _ in range(10):
                noise = rng.normal(130, sigma, self.gray.shape).clip(0, 255)
                fit = self.model.validate(noise.astype('uint8'), self.matrix, 'forward')
                self.assertIsNone(fit)

    def test_motion_roundtrip_and_barriers(self):
        rows = [camera_row(i) for i in range(3)]
        rows[1].update(scale=1.01, rotation=0.02, dy=0.4)
        h = transfer(self.matrix, 0, 2, rows, self.gray.shape)
        restored = transfer(h, 2, 0, rows, self.gray.shape)
        np.testing.assert_allclose(restored, self.matrix, atol=1e-12)
        for barrier in [dict(cut=True), dict(reliable=False), dict(scale=float('nan'))]:
            rows[1] = {**camera_row(1), **barrier}
            self.assertIsNone(transfer(self.matrix, 0, 2, rows, self.gray.shape))
            self.assertIsNone(transfer(self.matrix, 2, 0, rows, self.gray.shape))

    def test_anchor_can_recover_earlier_frame_but_cannot_cross_cut(self):
        rows = [camera_row(i) for i in range(5)]
        shifted = transfer(self.matrix, 0, 4, rows, self.gray.shape)
        fit = self.model.validate(self.gray, self.matrix, 'test')
        fit.matrix = shifted
        self.model.search = Mock(side_effect=[None, fit])
        proposals, _ = plan_block(rows, {0: self.rgb, 4: self.rgb}, 30, self.model)
        row = select_frame(self.gray, rows[0], proposals[0], self.model)
        self.assertTrue(row['court_trusted'])
        self.assertEqual(row['source'], 'backward')
        np.testing.assert_allclose(row['homography'], self.matrix, atol=1e-7)
        rows[-1].update(cut=True, shot=1)
        with self.assertRaises(ValueError):
            plan_block(rows, {}, 30, self.model)

    def test_static_fit_requires_long_term_alignment(self):
        images = [self.rgb, self.rgb.copy(), np.roll(self.rgb, 15, axis=1)]
        fit, reason = self.model.static_fit(images)
        self.assertIsNone(fit)
        self.assertEqual(reason, 'drift')
        images[-1] = self.rgb.copy()
        fit, _ = self.model.static_fit(images)
        self.assertIsNotNone(fit)
        expected = project(self.matrix, MODEL_KEYPOINTS)[0]
        actual = project(fit.matrix, MODEL_KEYPOINTS)[0]
        self.assertLess(np.max(np.linalg.norm(expected - actual, axis=1)), 3)

    def test_dynamic_reacquires_and_non_play_skips(self):
        rows = [camera_row(i, 'DYNAMIC') for i in range(2)]
        self.model.search = Mock(return_value=None)
        plan_block(rows, {0: self.rgb, 1: self.rgb}, 30, self.model)
        self.assertTrue(all(c.kwargs['force'] for c in self.model.search.call_args_list))
        groups = list(blocks([camera_row(0, 'NON_PLAY')], 30, self.config))
        self.assertEqual(groups[0][1], [])
        record = select_frame(self.gray, groups[0][0][0], [], self.model)
        self.assertEqual(record['reason'], 'non_play')

    def test_camera_binding_and_raw_coordinates(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'court.mp4'
            video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'),
                                    30, (640, 360))
            self.assertTrue(video.isOpened())
            for _ in range(5):
                video.write(cv2.resize(self.rgb[:, :, ::-1], (640, 360)))
            video.release()
            manifest = dict(status='complete', target='camera', method_version='camera-v1.3',
                            inputs=[file_identity(path)], summary={'frames': 5},
                            parameters={'fps': 30})
            (folder / 'manifest.json').write_text(json.dumps(manifest))
            rows = [camera_row(i, 'STATIC', 0) for i in range(5)]
            (folder / 'frames.json').write_text(json.dumps(rows))
            fit = self.model.validate(self.gray, self.matrix, 'test')
            with patch.object(CourtCalibrator, 'static_fit', return_value=(fit, 'median')):
                out = calibrate(path, folder, folder / 'run', preview=True)
            records = json.loads((out / 'frames.json').read_text())
            self.assertEqual(len(records), 5)
            self.assertTrue(all(r['court_trusted'] for r in records))
            expected = project(self.matrix, MODEL_KEYPOINTS)[0] / 2
            np.testing.assert_allclose(records[0]['keypoints'], expected)
            self.assertTrue((out / 'preview.mp4').is_file())
            with self.assertRaises(FileExistsError):
                calibrate(path, folder, out)
            rows[-1]['frame'] = 10
            (folder / 'frames.json').write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, 'sequence'):
                load_camera(folder, path)
            with self.assertRaisesRegex(ValueError, 'another video'):
                load_camera(folder, folder / 'frames.json')


if __name__ == '__main__':
    unittest.main()
