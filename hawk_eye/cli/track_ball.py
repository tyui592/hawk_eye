"""Track a single ball offline from Phase 3 candidate records."""

import argparse
from collections import Counter, deque
from dataclasses import asdict
import json
import math
from pathlib import Path

import cv2

from hawk_eye.cli.calibrate_court import load_camera
from hawk_eye.cli.detect_ball_candidates import load_courts
from hawk_eye.experiments.outputs import file_identity, finish_run, start_run
from hawk_eye.paths import ROOT
from hawk_eye.pipelines.ball_tracking import TrackingConfig, track


def load_candidates(run: Path, video: Path, camera_run: Path | None = None,
                    court_run: Path | None = None) -> tuple:
    """Verify all upstream identities and candidate coordinates before tracking."""
    manifest = json.loads((run / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['target'] != 'ball_candidates'
            or manifest['method_version'] not in ('adaptive-ball-v1',
                                                   'adaptive-ball-v1-dl')):
        raise ValueError('expected a completed Phase 3 candidate run')
    files = manifest['inputs']
    camera_run = camera_run or (ROOT / files[1]['path']).parent
    court_run = court_run or (ROOT / files[3]['path']).parent
    camera, fps, inputs = load_camera(camera_run, video)
    courts = load_courts(court_run, inputs, camera)
    inputs.extend(file_identity(court_run / name)
                  for name in ('manifest.json', 'frames.json'))
    if [f['sha256'] for f in files[:5]] != [f['sha256'] for f in inputs]:
        raise ValueError('candidate run input mismatch')
    inputs.extend(file_identity(run / name)
                  for name in ('manifest.json', 'frames.json'))
    rows = json.loads((run / 'frames.json').read_text())
    params = manifest['parameters']
    if (len(rows) != len(camera) or len(rows) != manifest['summary']['frames']
            or not math.isclose(fps, params['fps']) or not 1 <= params['top_k'] <= 100):
        raise ValueError('invalid candidate run metadata')
    capture = cv2.VideoCapture(str(video))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError('cannot read input video')
        height, width = frame.shape[:2]
    finally:
        capture.release()
    for row, court in zip(rows, courts):
        if any(row[key] != court[key]
               for key in ('frame', 'shot', 'state', 'court_trusted')):
            raise ValueError('candidate sequence mismatch')
        candidates = row['candidates']
        if (len(candidates) > params['top_k']
                or (row['state'] == 'NON_PLAY' and candidates)):
            raise ValueError('invalid candidate list')
        last = 1.0
        for point in candidates:
            if not (0 <= point['x'] < width and 0 <= point['y'] < height
                    and 0 <= point['score'] <= last):
                raise ValueError('invalid candidate point or rank')
            last = point['score']
    return rows, camera, courts, (height, width), fps, inputs


def render_preview(video: Path, output: Path, results: list[dict], fps: float,
                   shape: tuple[int, int]) -> None:
    """Draw measured and interpolated positions, breaking trails at missing data."""
    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             shape[::-1])
    trail = deque(maxlen=max(2, round(0.4 * fps)))
    last_track = None
    try:
        if not writer.isOpened():
            raise OSError('cannot open preview writer')
        for row in results:
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != shape:
                raise ValueError('video ended or changed size during preview')
            if row['track_id'] != last_track or row['position'] is None:
                trail.clear()
            last_track = row['track_id']
            if row['position'] is not None:
                xy = tuple(map(round, row['position']))
                trail.append(xy)
                for i in range(1, len(trail)):
                    cv2.line(frame, trail[i - 1], trail[i], (255, 205, 50),
                             2, cv2.LINE_AA)
                color = (65, 255, 100) if row['rank'] else (0, 185, 255)
                cv2.circle(frame, xy, 12, color, 2, cv2.LINE_AA)
            label = f"#{row['frame']}   {row['state']}   {row['source']}"
            for color, thickness in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
                cv2.putText(frame, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, color, thickness, cv2.LINE_AA)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def run_tracking(video_path: Path, candidate_run: Path, camera_run: Path | None = None,
                 court_run: Path | None = None, save_dir: Path | None = None,
                 preview: bool = False) -> Path:
    """Save one decision per input frame and optionally render a preview."""
    rows, camera, courts, shape, fps, inputs = load_candidates(
        candidate_run, video_path, camera_run, court_run)
    config = TrackingConfig()
    version = 'adaptive-track-v1'
    method = {'components': {'ball_tracking': {'algorithm': version}}}
    parameters = dict(**asdict(config), fps=fps, shape=shape, preview=preview)
    out = start_run(save_dir, 'ball_trajectory', version, 'tracking',
                    [video_path.name], parameters, inputs=inputs, method=method)
    results = track(rows, camera, courts, shape, fps, config)
    (out / 'frames.json').write_text(json.dumps(results, allow_nan=False) + '\n')
    if preview:
        render_preview(video_path, out / 'preview.mp4', results, fps, shape)
    counts = Counter(row['source'] for row in results)
    tracks = {r['track_id'] for r in results if r['track_id'] is not None}
    finish_run(out, dict(frames=len(rows), tracks=len(tracks), sources=dict(counts)))
    return out


def main() -> None:
    """Run the offline trajectory selector."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video_path', type=Path, required=True)
    parser.add_argument('--candidate_run', type=Path, required=True)
    parser.add_argument('--camera_run', type=Path)
    parser.add_argument('--court_run', type=Path)
    parser.add_argument('--save_dir', type=Path)
    parser.add_argument('--preview', action='store_true')
    cv2.setNumThreads(1)
    print(run_tracking(**vars(parser.parse_args())))


if __name__ == '__main__':
    main()
