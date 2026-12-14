"""Recover missing ball positions in a completed offline Phase 4 track."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path

import cv2

from hawk_eye.cli.track_ball import load_candidates, render_preview
from hawk_eye.experiments.outputs import file_identity, finish_run, start_run
from hawk_eye.paths import ROOT
from hawk_eye.pipelines.track_recovery import RecoveryConfig, recover


def _validate_frame(row: dict, candidates: dict, shape: tuple[int, int]) -> None:
    if any(row[k] != candidates[k] for k in ('frame', 'shot', 'state')):
        raise ValueError('track sequence mismatch')
    source = row['source']
    if (source == 'non_play') != (row['state'] == 'NON_PLAY'):
        raise ValueError('track state mismatch')
    rank = row['rank']
    position = row['position']
    if source in ('missing', 'non_play', 'pre_release'):
        if (any(v is not None for v in (position, rank, row['track_id']))
                or row['score'] != 0.0):
            raise ValueError('invalid empty track record')
        return
    height, width = shape
    if (not isinstance(position, list) or len(position) != 2
            or not 0 <= position[0] < width or not 0 <= position[1] < height
            or type(row['track_id']) is not int or row['track_id'] < 1):
        raise ValueError('invalid track position or ID')
    if source == 'observed':
        if (type(rank) is not int or not 1 <= rank <= len(candidates['candidates'])
                or row['score'] != 1.0):
            raise ValueError('invalid observation')
    elif source != 'interpolated' or rank is not None or row['score'] != 0.75:
        raise ValueError('invalid track source or score')


def run_refinement(
    video_path: Path, track_run: Path, save_dir: Path | None = None,
    preview: bool = False, candidate_run: Path | None = None,
    camera_run: Path | None = None, court_run: Path | None = None,
) -> Path:
    """Bind the original artifacts and write a separate refined trajectory."""
    manifest = json.loads((track_run / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['target'] != 'ball_trajectory'
            or manifest['method_version'] != 'adaptive-track-v1'):
        raise ValueError('expected a completed Phase 4 track')
    files = manifest['inputs']
    candidate_run = candidate_run or (ROOT / files[5]['path']).parent
    candidates, camera, _, shape, fps, inputs = load_candidates(
        candidate_run, video_path, camera_run, court_run)
    if [f['sha256'] for f in files] != [f['sha256'] for f in inputs]:
        raise ValueError('track input mismatch')
    tracks = json.loads((track_run / 'frames.json').read_text())
    params = manifest['parameters']
    if (len(tracks) != len(camera) or len(tracks) != manifest['summary']['frames']
            or not math.isclose(fps, params['fps']) or list(shape) != params['shape']):
        raise ValueError('invalid track metadata')
    for row, points in zip(tracks, candidates):
        _validate_frame(row, points, shape)
    inputs.extend(file_identity(track_run / name)
                  for name in ('manifest.json', 'frames.json'))
    config = RecoveryConfig()
    version = 'adaptive-track-v2'
    method = {'components': {'ball_tracking': {'algorithm': version}}}
    parameters = dict(**asdict(config), fps=fps, shape=shape, preview=preview)
    out = start_run(save_dir, 'ball_trajectory', version, 'recovery',
                    [video_path.name], parameters, inputs=inputs, method=method)
    results = recover(tracks, candidates, camera, shape, fps, config)
    (out / 'frames.json').write_text(json.dumps(results, allow_nan=False) + '\n')
    if preview:
        render_preview(video_path, out / 'preview.mp4', results, fps, shape)
    sources = Counter(r['source'] for r in results)
    added = Counter(new['source'] for old, new in zip(tracks, results) if old != new)
    ids = {r['track_id'] for r in results if r['track_id'] is not None}
    finish_run(out, dict(frames=len(tracks), tracks=len(ids),
                         sources=dict(sources), added=dict(added)))
    return out


def main() -> None:
    """Run offline missing-position recovery."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video_path', type=Path, required=True)
    parser.add_argument('--track_run', type=Path, required=True)
    parser.add_argument('--candidate_run', type=Path)
    parser.add_argument('--camera_run', type=Path)
    parser.add_argument('--court_run', type=Path)
    parser.add_argument('--save_dir', type=Path)
    parser.add_argument('--preview', action='store_true')
    cv2.setNumThreads(1)
    print(run_refinement(**vars(parser.parse_args())))


if __name__ == '__main__':
    main()
