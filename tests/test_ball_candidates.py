"""Validate offline proposal fusion, boundaries and saved coordinates."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from hawk_eye.cli.detect_ball_candidates import detect
from hawk_eye.experiments.outputs import file_identity
from hawk_eye.pipelines.ball_candidates import (
    CandidateConfig,
    Proposal,
    fuse,
    generate,
    heatmap_peaks,
    rank,
    reference,
    temporal_support,
)


def camera(index, state='STATIC', dx=0):
    return dict(frame=index, shot=0, state=state, reliable=index > 0, cut=False,
                dx=dx, dy=0, scale=1, rotation=0)


def court(row):
    return dict(frame=row['frame'], state=row['state'], shot=row['shot'],
                court_trusted=False, keypoints=None)


def scene(offset=0, ball=None):
    frame = np.full((180, 640, 3), 38, np.uint8)
    cv2.rectangle(frame, (60 + offset, 45), (64 + offset, 49), (0, 255, 255), -1)
    if ball:
        cv2.circle(frame, ball, 2, (230, 230, 230), -1)
    return frame


class CandidateTest(unittest.TestCase):
    def setUp(self):
        self.config = CandidateConfig()

    def test_local_maxima_ignore_plateaus_and_rescale(self):
        heatmap = np.zeros((8, 16), np.float32)
        heatmap[2, 5:7] = (0.9, 0.8)
        heatmap[6, 3] = 0.7
        peaks = heatmap_peaks(heatmap, (160, 320), self.config)
        self.assertEqual([(p.x, p.y) for p in peaks], [(100, 40), (60, 120)])
        self.assertFalse(heatmap_peaks(heatmap * 0 + 0.6, (160, 320), self.config))
        heatmap[1, 1] = np.nan
        with self.assertRaises(ValueError):
            heatmap_peaks(heatmap, (160, 320), self.config)

    def test_fusion_counts_each_source_once_and_softens_court_penalty(self):
        items = [Proposal(100, 80, 0.7, 'near'), Proposal(103, 79, 0.6, 'near'),
                 Proposal(102, 79, 0.5, 'wide'), Proposal(920, 70, 0.9, 'hourglass')]
        points = np.array([[90, 70], [300, 140]])
        merged = fuse(items, points, self.config)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]['sources'], {'near': 0.7, 'wide': 0.5})
        self.assertEqual(merged[0]['x'], 100)
        self.assertGreater(merged[0]['score'], 0.7)
        self.assertGreater(merged[1]['score'], 0)
        self.assertEqual(fuse(items, None, self.config)[0]['x'], 920)
        kept = rank(merged, np.zeros(2), CandidateConfig(top_k=1), (180, 640))
        self.assertEqual(len(kept), 1)
        self.assertEqual((kept[0]['x'], kept[0]['y']), (50, 40))

    def test_temporal_bonus_requires_motion_and_consistent_direction(self):
        def at(x):
            return [dict(x=x, y=12, score=0.5)]
        self.assertAlmostEqual(temporal_support(at(0), at(10), at(20), 30)[0], 0.5)
        for x in (0, 10, 60):
            self.assertEqual(temporal_support(at(0), at(10), at(x), 30)[0], 0)

    def test_pan_alignment_in_both_directions_and_invalid_edges(self):
        rows = [camera(i, 'STABILIZABLE', 8) for i in range(3)]
        gray = {i: cv2.cvtColor(scene(i * 4), cv2.COLOR_BGR2GRAY) for i in range(3)}
        for offset in (-1, 1):
            warped = reference(gray, rows, 1, offset)
            np.testing.assert_array_equal(warped[:, 5:-5], gray[1][:, 5:-5])
        rows[1]['reliable'] = False
        self.assertIsNone(reference(gray, rows, 0, 2))
        rows[1].update(reliable=True, state='NON_PLAY')
        self.assertIsNone(reference(gray, rows, 2, -2))
        rows[1].update(state='STATIC', cut=True)
        self.assertIsNone(reference(gray, rows, 0, 2))

    def test_motion_suppresses_static_yellow_graphics_without_court(self):
        rows = [camera(i) for i in range(7)]
        frames = [scene(ball=(120 + i * 8, 80)) for i in range(7)]
        courts = list(map(court, rows))
        stream = generate(frames, rows, courts, 30, self.config, workers=1)
        serial = [r for _, r in stream]
        threaded = [r for _, r in generate(frames, rows, courts, 30, self.config)]
        self.assertEqual(serial, threaded)
        for i, result in enumerate(serial):
            self.assertEqual(len(result['candidates']), 1)
            point = result['candidates'][0]
            self.assertAlmostEqual(point['x'], 120 + i * 8, delta=1)
            self.assertAlmostEqual(point['y'], 80, delta=1)
        self.assertGreater(serial[3]['candidates'][0]['support'], 0)

    def test_wide_window_recovers_a_slow_ball(self):
        rows = [camera(i) for i in range(7)]
        frames = [scene(ball=(100 if i in (0, 6) else 108, 90)) for i in range(7)]
        _, center = list(generate(frames, rows, list(map(court, rows)),
                                  30, self.config))[3]
        self.assertEqual(list(center['candidates'][0]['sources']), ['wide'])

    def test_cut_and_non_play_reset_sequence_model(self):
        rows = [camera(i) for i in range(8)]
        rows[2]['state'] = 'NON_PLAY'
        for row in rows[5:]:
            row['shot'] = 1
        rows[5]['cut'] = True
        calls = []

        def predict(batch):
            calls.append([int(img[0, 0, 0]) for img in batch])
            return np.eye(1, 16, 4, dtype=np.float32)

        frames = [np.full((180, 640, 3), i, np.uint8) for i in range(len(rows))]
        results = [r for _, r in generate(frames, rows, list(map(court, rows)),
                                           30, self.config, predict, num_seq=2)]
        self.assertEqual(calls, [[0, 1], [3, 4], [5, 6], [6, 7]])
        self.assertFalse(results[2]['candidates'])
        self.assertFalse(results[5]['candidates'])
        self.assertEqual(results[6]['candidates'][0]['x'], 160)
        with self.assertRaisesRegex(ValueError, 'shorter'):
            list(generate(frames[:-1], rows, list(map(court, rows)), 30, self.config))

    def test_cli_links_runs_and_rejects_stale_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'test.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'),
                                     30, (640, 180))
            rows = [camera(i) for i in range(5)]
            for i in range(5):
                writer.write(scene(ball=(120 + i * 8, 80)))
            writer.release()
            inputs = [file_identity(video)]
            for target, version, records in [
                ('camera', 'camera-v1.3', rows),
                ('court_video', 'adaptive-court-v1.1', list(map(court, rows))),
            ]:
                folder = root / target
                folder.mkdir()
                manifest = dict(status='complete', inputs=inputs, target=target,
                                method_version=version, parameters={'fps': 30},
                                summary={'frames': 5})
                (folder / 'manifest.json').write_text(json.dumps(manifest))
                (folder / 'frames.json').write_text(json.dumps(records))
                inputs.extend(file_identity(folder / f)
                              for f in ('manifest.json', 'frames.json'))
            args = (video, root / 'camera', root / 'court_video')
            out = detect(*args, root / 'out', preview=True)
            self.assertEqual(json.loads((out / 'manifest.json').read_text())['status'],
                             'complete')
            self.assertTrue((out / 'preview.mp4').is_file())
            result = json.loads((out / 'frames.json').read_text())
            self.assertEqual([r['frame'] for r in result], list(range(5)))
            self.assertAlmostEqual(result[2]['candidates'][0]['x'], 136, delta=1)
            rows[3]['reliable'] = False
            (root / 'camera/frames.json').write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, 'another video or camera'):
                detect(*args, root / 'other')


if __name__ == '__main__':
    unittest.main()
