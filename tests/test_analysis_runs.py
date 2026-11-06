"""Protect data identity, evaluation categories and archival integrity."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
import contextlib
import io

from hawk_eye.cli.archive_outputs import archive
from hawk_eye.cli.compare_runs import comparison_key
from hawk_eye.cli.eval_reviewed_ball import check_splits, load_review, check_overlaps
from hawk_eye.evaluation.ball_locations import frame_outcome, summarize_outcomes, improvement
from hawk_eye.experiments.methods import resolve_method


class AnalysisRunsTest(unittest.TestCase):
    def test_misplaced_and_absent_predictions_are_not_misses(self):
        outcomes = [frame_outcome((50, 50), 1, (10, 10)),
                    frame_outcome((10, 10), 1, None),
                    frame_outcome(None, 0, (10, 10)),
                    frame_outcome((10, 10), 1, (10, 10)),
                    frame_outcome(None, 0, None)]
        self.assertEqual(outcomes, ['wrong_location', 'false_presence', 'miss', 'correct', 'correct_absence'])
        summary = summarize_outcomes(outcomes + ['unreviewed'])
        self.assertEqual(summary['reviewed_frames'], 5)
        self.assertEqual(summary['wrong_rate'], .4)
        self.assertEqual(summary['miss_rate'], .2)

    def test_pixel_and_score_boundaries_and_resolution_scaling(self):
        self.assertEqual(frame_outcome((17, 10), 1, (10, 10)), 'wrong_location')
        self.assertEqual(frame_outcome((10, 10), .5, (10, 10)), 'miss')
        self.assertEqual(frame_outcome((32, 20), 1, (20, 20), width=2560), 'correct')
        self.assertEqual(frame_outcome((10, 10), 1, None, reviewed=False), 'unreviewed')
        self.assertEqual(frame_outcome(None, 1, None), 'correct_absence')

    def test_target_is_relative_and_miss_cap_is_percentage_points(self):
        baseline = {'wrong_rate': .2, 'miss_rate': .1}
        self.assertTrue(improvement(baseline, {'wrong_rate': .14, 'miss_rate': .13})['passed'])
        self.assertFalse(improvement(baseline, {'wrong_rate': .14, 'miss_rate': .131})['passed'])
        self.assertFalse(improvement({'wrong_rate': 0, 'miss_rate': 0}, baseline)['measurable'])
        self.assertIsNone(summarize_outcomes(['unreviewed'])['wrong_rate'])

    def test_method_fingerprint_changes_with_component_settings(self):
        args = argparse.Namespace(method='baseline-v1', params='{}')
        base, params = resolve_method(args)
        args.params = '{"diff_threshold": 20}'
        changed, _ = resolve_method(args)
        self.assertNotEqual(base['version'], changed['version'])
        self.assertFalse(params['motion_prior'])
        args.method, args.params = 'motion-v1', '{}'
        motion, params = resolve_method(args)
        self.assertTrue(params['motion_prior'])
        self.assertEqual(motion['components']['motion_filter']['algorithm'], 'reachable-v3b')
        args.court_min_score = .7
        changed, _ = resolve_method(args)
        self.assertNotEqual(motion['version'], changed['version'])

    def test_archive_preserves_bytes_and_relative_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root, backup = Path(directory) / 'outputs', Path(directory) / 'backup'
            (root / 'old').mkdir(parents=True)
            (root / 'old' / 'result').write_bytes(b'important result\x00')
            (root / 'alias').symlink_to('old', target_is_directory=True)
            record = archive(root, backup)
            self.assertTrue(record['verified'])
            self.assertEqual((backup / 'outputs' / 'alias' / 'result').read_bytes(), b'important result\x00')
            self.assertEqual(list(p.name for p in root.iterdir()), ['ARCHIVE.md'])
            with self.assertRaises(ValueError):
                archive(root, backup)

    def test_changed_labels_prevent_comparison(self):
        base = {'target': 'pipeline', 'dataset': ['video'], 'inputs': [{'sha256': 'a'}],
                'metric_protocol': {'id': 'ball-location-v1'}}
        changed = dict(base, inputs=[{'sha256': 'b'}])
        self.assertNotEqual(comparison_key(base), comparison_key(changed))

    def test_original_video_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, digest in [('dev', 'one'), ('eval', 'two')]:
                (root / split).mkdir()
                (root / split / 'labels.draft.json').write_text(json.dumps(
                    {'source_id': 'same-original-video', 'source': {'sha256': digest}, 'split': split}))
            with self.assertRaises(ValueError):
                check_splits(root)

    def test_unreviewed_labels_cannot_create_accuracy_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'labels.json'
            row = {'fps': 30, 'split': 'dev', 'reviewer': '', 'frames': []}
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'reviewer'):
                load_review(path)

    def test_reviewed_only_files_cannot_bypass_split_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('dev', 'eval'):
                (root / split).mkdir()
                (root / split / 'labels.json').write_text(json.dumps(
                    {'source_id': 'same-video', 'source': {'sha256': split}, 'split': split}))
            with self.assertRaises(ValueError):
                check_splits(root)

    def test_overlapping_original_segments_cannot_double_weight_frames(self):
        first = {'source_id': 'one-video', 'fps': 30, 'frames': [{'frame': 0}]}
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            check_overlaps([first, first])
        check_overlaps([first, dict(first, source_offset_seconds=1)])

    def test_reviewed_evaluation_saves_verified_scope_and_all_outcomes(self):
        import cv2
        import numpy as np
        from hawk_eye.cli.eval_reviewed_ball import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data'
            data.mkdir()
            frames = []
            for i in range(9):
                name = f'{i}.png'
                cv2.imwrite(str(data / name), np.zeros((64, 64, 3), dtype=np.uint8))
                frames.append({'frame': i, 'file': name, 'width': 64, 'height': 64,
                               'status': 'visible', 'x': 10, 'y': 10})
            labels = {'source_id': 'synthetic-test-only', 'source': {'sha256': 'fixture'},
                      'split': 'dev', 'fps': 30, 'reviewer': 'synthetic-fixture',
                      'reviewed_at': 'test', 'frames': frames}
            (data / 'labels.json').write_text(json.dumps(labels))
            config = json.loads((Path(__file__).resolve().parents[1] / 'configs/methods/baseline-v1.json').read_text())
            config['components']['court_detection']['algorithm'] = 'disabled'
            config_path = root / 'method.json'
            config_path.write_text(json.dumps(config))
            output = root / 'run'
            args = argparse.Namespace(data_root=data, split='dev', method_config=config_path,
                                      params='{}', save_dir=output)
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate(args)
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'complete')
            self.assertEqual(manifest['summary']['locations']['counts']['miss'], 9)
            self.assertEqual(manifest['inputs'][0]['asset_count'], 9)
            self.assertEqual(manifest['metric_protocol']['split'], 'dev')

    def test_ungated_video_keeps_frame_coordinates_and_scores(self):
        import cv2
        import numpy as np
        from hawk_eye.evaluation.visualize_ball import render_video
        from hawk_eye.models.ball_detector.classical import ClassicalBallTracker
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / 'input.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            args = argparse.Namespace(fps=None, no_court_gate=True, max_frames=None, compare_motion=False,
                                      chunk=900, trail=10, show_cands=False, params='{}')
            with contextlib.redirect_stderr(io.StringIO()):
                summary = render_video(video, root / 'output.mp4', ClassicalBallTracker(), args)
            rows = json.loads((root / 'output.ball.json').read_text())
            self.assertEqual(summary['frames'], 12)
            self.assertEqual([r['frame'] for r in rows], list(range(12)))
            self.assertTrue(all(r['pred'] is None and r['score'] == 0 for r in rows))


if __name__ == '__main__':
    unittest.main()
