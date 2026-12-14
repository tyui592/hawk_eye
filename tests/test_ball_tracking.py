"""Regression tests for offline selection, shot isolation and artifact binding."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from hawk_eye.cli.refine_track import run_refinement
from hawk_eye.cli.track_ball import run_tracking
from hawk_eye.experiments.outputs import file_identity
from hawk_eye.pipelines.ball_tracking import TrackingConfig, track


def point(x, y=150, score=0.9):
    return dict(x=x, y=y, score=score)


def scene(count=24, dx=0):
    rows, camera, courts = [], [], []
    for i in range(count):
        common = dict(frame=i, shot=0, state='STABILIZABLE' if dx else 'STATIC')
        camera.append(dict(**common, cut=False, reliable=i > 0, dx=dx, dy=0,
                           rotation=0, scale=1))
        courts.append(dict(**common, court_trusted=False, keypoints=None))
        rows.append(dict(**common, court_trusted=False,
                         candidates=[point(100 + (8 + dx) * i)]))
    return rows, camera, courts


def solve(data, fps=30, **options):
    return track(*data, (720, 1280), fps, TrackingConfig(**options))


class BallTrackingTest(unittest.TestCase):
    def test_can_choose_nothing_over_a_static_spare_or_isolated_peak(self):
        data = scene(count=50)
        for row in data[0]:
            row['candidates'] = [point(200, score=1.0)]
        data[0][25]['candidates'] = [point(1000)]
        self.assertTrue(all(r['position'] is None for r in solve(data)))

    def test_prefers_coherent_second_rank_to_clutter(self):
        data = scene()
        for i, row in enumerate(data[0]):
            row['candidates'].insert(0, point(660 + i % 2 * 410, score=0.99))
        result = solve(data)
        self.assertTrue(all(r['rank'] == 2 for r in result))
        self.assertAlmostEqual(result[10]['position'][0], 180.8)

    def test_missing_bridge_needs_both_sides_and_preserves_source(self):
        data = scene()
        for t in (0, 10, 11, 23):
            data[0][t]['candidates'] = []
        result = solve(data, velocity_offset=0)
        for t in (10, 11):
            self.assertEqual(result[t]['source'], 'interpolated')
            self.assertIsNone(result[t]['rank'])
            np.testing.assert_allclose(result[t]['position'], [100 + 8 * t, 150])
        for t in (0, 23):
            self.assertEqual(result[t]['source'], 'missing')
        self.assertEqual(result[12]['source'], 'observed')

    def test_long_gap_restarts_instead_of_extrapolating(self):
        data = scene(count=36)
        for t in range(11, 24):
            data[0][t]['candidates'] = []
        result = solve(data)
        self.assertTrue(all(r['position'] is None for r in result[11:24]))
        self.assertEqual((result[10]['track_id'], result[24]['track_id']), (1, 2))

    def test_cut_unreliable_edge_and_non_play_reset_the_path(self):
        for boundary in ('cut', 'unreliable', 'non_play'):
            with self.subTest(boundary=boundary):
                rows, camera, courts = scene()
                if boundary == 'cut':
                    camera[12]['cut'] = True
                    for row in rows[12:]:
                        row['shot'] = 1
                elif boundary == 'unreliable':
                    camera[12]['reliable'] = False
                else:
                    rows[12]['state'] = 'NON_PLAY'
                result = solve((rows, camera, courts))
                self.assertEqual(result[11]['track_id'], 1)
                self.assertEqual(result[13]['track_id'], 2)
                if boundary == 'non_play':
                    self.assertIsNone(result[12]['position'])
                    self.assertEqual(result[12]['source'], 'non_play')

    def test_motion_compensation_and_rescaling(self):
        data = scene(dx=7)
        for i, row in enumerate(data[0]):
            row['candidates'].insert(0, point(640 + 7 * i, score=1))
        for t in (9, 10):
            data[0][t]['candidates'] = []
        full = solve(data)
        for row in data[0]:
            for p in row['candidates']:
                p['x'] /= 2
                p['y'] /= 2
        half = track(*data, (360, 640), 30)
        self.assertEqual(full[10]['source'], 'interpolated')
        self.assertAlmostEqual(full[10]['position'][0], 250.8)
        for a, b in zip(full, half):
            np.testing.assert_allclose(a['position'], np.array(b['position']) * 2)

    def test_supported_direction_change_does_not_force_a_reset(self):
        data = scene()
        for i, row in enumerate(data[0]):
            row['candidates'] = [point(400 + 8 * i, 370 - 12 * abs(i - 12))]
        result = solve(data)
        self.assertEqual(result[6]['track_id'], 1)
        self.assertEqual(result[18]['track_id'], 1)

    def test_service_prefix_requires_a_visible_far_baseline_and_arc(self):
        data = scene(52)
        rows, _, courts = data
        for t, row in enumerate(rows):
            row['candidates'] = []
            if t >= 12:
                row['candidates'] = [point(580, 170 + abs(32 - t) * 4)]
        self.assertEqual(solve(data)[13]['source'], 'observed')
        for court in courts:
            court.update(court_trusted=True,
                         keypoints=[[430, 270], [730, 270], [80, 610], [1180, 610]])
        result = solve(data)
        self.assertEqual(result[13]['source'], 'pre_release')
        self.assertIsNone(result[13]['position'])
        self.assertIsNotNone(result[24]['position'])

    def test_cli_rejects_mismatched_artifacts_and_reuses_no_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'input.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'),
                                     30, (640, 360))
            self.assertTrue(writer.isOpened())
            rows, camera, courts = scene(12)
            for _ in rows:
                writer.write(np.zeros((360, 640, 3), np.uint8))
            writer.release()
            inputs = [file_identity(video)]
            for target, version, records in [
                ('camera', 'camera-v1.3', camera),
                ('court_video', 'adaptive-court-v1.1', courts),
                ('ball_candidates', 'adaptive-ball-v1', rows),
            ]:
                folder = root / target
                folder.mkdir()
                manifest = dict(status='complete', target=target, method_version=version,
                                inputs=inputs, parameters={'fps': 30, 'top_k': 10},
                                summary={'frames': len(rows)})
                (folder / 'manifest.json').write_text(json.dumps(manifest))
                (folder / 'frames.json').write_text(json.dumps(records))
                inputs.extend(file_identity(folder / name)
                              for name in ('manifest.json', 'frames.json'))
            out = run_tracking(video, folder, save_dir=root / 'out', preview=True)
            results = json.loads((out / 'frames.json').read_text())
            self.assertEqual(len(results), len(rows))
            self.assertTrue((out / 'preview.mp4').is_file())
            with self.assertRaises(FileExistsError):
                run_tracking(video, folder, save_dir=out)
            refined = run_refinement(video, out, save_dir=root / 'refined', preview=True)
            self.assertTrue((refined / 'preview.mp4').is_file())
            with self.assertRaises(FileExistsError):
                run_refinement(video, out, save_dir=refined)
            with self.assertRaisesRegex(ValueError, 'Phase 4'):
                run_refinement(video, refined)
            results[1]['frame'] = 3
            (out / 'frames.json').write_text(json.dumps(results))
            with self.assertRaisesRegex(ValueError, 'track sequence'):
                run_refinement(video, out)
            rows[1]['candidates'][0]['score'] = 0.4
            (folder / 'frames.json').write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, 'track input mismatch'):
                run_refinement(video, out)
            rows[1]['candidates'][0]['score'] = float('nan')
            (folder / 'frames.json').write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, 'invalid candidate'):
                run_tracking(video, folder, save_dir=root / 'bad')
            camera[2]['dx'] = 1
            (root / 'camera/frames.json').write_text(json.dumps(camera))
            with self.assertRaisesRegex(ValueError, 'another video or camera'):
                run_tracking(video, folder, save_dir=root / 'bad')


if __name__ == '__main__':
    unittest.main()
