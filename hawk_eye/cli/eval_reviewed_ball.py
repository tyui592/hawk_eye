"""Evaluate complete pipeline configurations on manually reviewed video frames."""

import argparse
import json
import math
from pathlib import Path
import time

import cv2

from hawk_eye.evaluation.ball_locations import PROTOCOL, frame_outcome, summarize_outcomes
from hawk_eye.experiments.methods import add_method_arguments, resolve_method
from hawk_eye.experiments.outputs import asset_identity, file_identity, start_run, finish_run
from hawk_eye.models.ball_detector.classical import ClassicalBallTracker
from hawk_eye.pipelines.court_gate import CourtGate, track_court_segments


def check_splits(root):
    """Reject original-source overlap even in unreviewed datasets."""
    sources = {}
    paths = set(Path(root).rglob('labels.draft.json')) | set(Path(root).rglob('labels.json'))
    for path in sorted(paths):
        row = json.loads(path.read_text())
        for identity in (row['source_id'], row['source']['sha256']):
            if identity in sources and sources[identity] != row['split']:
                raise ValueError(f'source appears in both dev and eval: {row["source_id"]}')
            sources[identity] = row['split']
        reviewed = path.with_name('labels.json')
        if path.name == 'labels.draft.json' and reviewed.exists():
            actual = json.loads(reviewed.read_text())
            for key in ('source_id', 'split', 'source'):
                if actual[key] != row[key]:
                    raise ValueError(f'review identity differs from draft: {reviewed}')


def load_review(path):
    """Validate reviewed labels and preserve uncertainty as unscored frames."""
    row = json.loads(Path(path).read_text())
    if not row.get('reviewer', '').strip() or not row.get('reviewed_at'):
        raise ValueError(f'missing reviewer or review timestamp: {path}')
    if row['split'] not in ('dev', 'eval') or not math.isfinite(row['fps']) or row['fps'] <= 0:
        raise ValueError('invalid split or fps')
    frames = row['frames']
    if not frames or [f['frame'] for f in frames] != list(range(frames[0]['frame'], frames[0]['frame'] + len(frames))):
        raise ValueError('review frames must be consecutive and unique')
    reviewed = 0
    for frame in frames:
        if frame['status'] not in ('visible', 'absent', 'uncertain', 'unreviewed'):
            raise ValueError('invalid review status')
        if Path(frame['file']).name != frame['file']:
            raise ValueError('frame file must be a local filename')
        if frame['status'] == 'visible':
            if any(not isinstance(frame[k], (int, float)) or not math.isfinite(frame[k]) for k in ('x', 'y')):
                raise ValueError('visible ball requires finite coordinates')
            if not (0 <= frame['x'] < frame['width'] and 0 <= frame['y'] < frame['height']):
                raise ValueError('ball label outside image')
        elif frame['x'] is not None or frame['y'] is not None:
            raise ValueError('non-visible label must have null coordinates')
        reviewed += frame['status'] in ('visible', 'absent')
    if reviewed == 0:
        raise ValueError(f'no verified, scorable frames: {path}')
    return row


def check_overlaps(datasets):
    """Reject repeated original frames instead of weighting them twice."""
    seen = set()
    for dataset in datasets:
        for frame in dataset['frames']:
            timestamp = dataset.get('source_offset_seconds', 0) + frame['frame'] / dataset['fps']
            if 'source_time_seconds' in frame and abs(frame['source_time_seconds'] - timestamp) > 1e-6:
                raise ValueError('frame timestamp differs from source offset')
            key = (dataset['source_id'], round(timestamp, 6))
            if key in seen:
                raise ValueError(f'overlapping original frame: {key}')
            seen.add(key)


def evaluate(args):
    """Run the selected pipeline and save per-frame outcomes and provenance."""
    check_splits(args.data_root)
    paths = sorted(p for p in args.data_root.rglob('labels.json')
                   if json.loads(p.read_text())['split'] == args.split)
    if not paths:
        raise ValueError(f'no reviewed {args.split} labels; open review.html and export labels.json first')
    datasets = [load_review(p) for p in paths]
    check_overlaps(datasets)
    method, params = resolve_method(args)
    runtime = method['runtime']
    identities = []
    for path, dataset in zip(paths, datasets):
        identity = file_identity(path)
        identity.update(asset_identity(path.parent / f['file'] for f in dataset['frames']))
        identities.append(identity)
    protocol = dict(PROTOCOL, split=args.split, timing_scope='decode + gate + tracking + scoring')
    out = start_run(args.save_dir, 'pipeline', method['version'], 'reviewed-evaluation',
                    [d['source_id'] for d in datasets], params, method=method,
                    inputs=identities, protocol=protocol)
    rows = []
    started = time.perf_counter()
    for path, dataset in zip(paths, datasets):
        frames = [cv2.imread(str(path.parent / f['file'])) for f in dataset['frames']]
        if any(image is None for image in frames):
            raise ValueError('unreadable review frame')
        for frame, label in zip(frames, dataset['frames']):
            if frame.shape[:2] != (label['height'], label['width']):
                raise ValueError('label dimensions differ from frame')
        tracker = ClassicalBallTracker(**params)
        tracker.fps = runtime['fps_override'] or dataset['fps']
        court = method['components']['court_detection']
        gate = None
        if court['algorithm'] != 'disabled':
            gate = CourtGate(interval=runtime['court_interval'] or max(1, round(tracker.fps)),
                             min_score=runtime['court_min_score'], detector_params=court['parameters'],
                             policy=runtime['court_gate_policy'])
        positions, scores, records = [], [], [] if gate else None
        for start in range(0, len(frames), runtime['chunk']):
            batch = frames[start:start + runtime['chunk']]
            batch_records = gate(batch) if gate else None
            p, s, _ = track_court_segments(batch, tracker, batch_records) if gate else tracker(batch)
            positions.extend(p)
            scores.extend(s)
            if gate:
                records.extend(batch_records)
        for i, (label, position, score) in enumerate(zip(dataset['frames'], positions, scores)):
            gt = [label['x'], label['y']] if label['status'] == 'visible' else None
            outcome = frame_outcome(position, score, gt, label['width'],
                                    label['status'] in ('visible', 'absent'))
            rows.append({'source_id': dataset['source_id'], 'frame': label['frame'],
                         'gt': gt, 'label_status': label['status'],
                         'pred': list(map(float, position)) if position is not None else None,
                         'score': float(score), 'outcome': outcome,
                         'court': records[i] if records else None})
    elapsed = time.perf_counter() - started
    summary = {'locations': summarize_outcomes(r['outcome'] for r in rows),
               'elapsed_seconds': elapsed, 'frames_per_second': len(rows) / elapsed,
               'split': args.split, 'human_reviewed': True,
               'timing_scope': protocol['timing_scope']}
    (out / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
    finish_run(out, summary)
    print(out)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    add_method_arguments(parser)
    parser.add_argument('--data_root', type=Path, default=Path('data/ball_review'))
    parser.add_argument('--split', choices=['dev', 'eval'], required=True)
    parser.add_argument('--params', default='{}')
    parser.add_argument('--save_dir', type=Path)
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
