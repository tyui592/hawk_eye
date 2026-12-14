"""Calibrate courts offline from a completed camera analysis."""

import argparse
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import groupby
import json
import math
from pathlib import Path

import cv2
import numpy as np

from hawk_eye.experiments.outputs import file_identity, finish_run, start_run
from hawk_eye.models.court_detector.classical import MODEL_SEGMENTS, project
from hawk_eye.pipelines.adaptive_court import (
    CourtCalibrator,
    CourtConfig,
    fit_keypoints,
    plan_block,
    sample_indices,
    select_frame,
)


def load_camera(run: Path, video: Path) -> tuple[list[dict], float, list[dict]]:
    """Verify the source identity, timing and continuity of camera records."""
    manifest = json.loads((run / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['target'] != 'camera'
            or manifest['method_version'] != 'camera-v1.3'):
        raise ValueError('expected completed camera-v1.3 analysis')
    identity = file_identity(video)
    if identity['sha256'] != manifest['inputs'][0]['sha256']:
        raise ValueError('camera analysis belongs to another video')
    rows = json.loads((run / 'frames.json').read_text())
    fps = manifest['parameters']['fps']
    if not rows or len(rows) != manifest['summary']['frames']:
        raise ValueError('incomplete camera frame list')
    shot = 0
    for index, row in enumerate(rows):
        shot += int(row['cut'])
        if (row['frame'] != index or row['shot'] != shot or (index == 0 and shot)
                or row['state'] not in {'STATIC', 'STABILIZABLE', 'DYNAMIC',
                                        'UNCERTAIN', 'NON_PLAY'}):
            raise ValueError('invalid camera frame sequence')
    capture = cv2.VideoCapture(str(video))
    try:
        reported_fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isclose(fps, reported_fps, abs_tol=0.001):
            raise ValueError('video fps differs from the camera analysis')
    finally:
        capture.release()
    return rows, fps, [identity, file_identity(run / 'manifest.json'),
                       file_identity(run / 'frames.json')]


def hourglass(path: Path) -> Callable[[np.ndarray], np.ndarray | None]:
    """Load an optional CUDA court checkpoint only when requested."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for Hourglass proposals')

    from hawk_eye.models import get_model
    from hawk_eye.utils.misc import load_pickle, to_inputs

    args = load_pickle(path.parent.parent / 'arguments.pkl')
    if args.task != 'court' or getattr(args, 'num_seq', 1) != 1:
        raise ValueError('expected a single-frame court checkpoint')
    model, _, post = get_model(args, torch.device('cuda'))
    model.load_state_dict(torch.load(path, map_location='cuda', weights_only=True))
    model.eval()

    @torch.inference_mode()
    def predict(rgb):
        inputs = to_inputs(rgb, args.imsize)
        outputs = model(inputs['image'].cuda())
        points, scores = post.heatmap2points(outputs, inputs['raw_size'])
        return fit_keypoints(np.asarray(points[0]), np.asarray(scores[0]))

    return predict


def blocks(rows: list[dict], fps: float,
           config: CourtConfig) -> Iterator[tuple[list[dict], list[int]]]:
    """Bound the sample memory while preserving shot and state boundaries."""
    for (_, state), group in groupby(rows, key=lambda r: (r['shot'], r['state'])):
        scene = list(group)
        size = max(1, round(12 * fps))
        for start in range(0, len(scene), size):
            block = scene[start:start + size]
            indices = sample_indices(block, fps, config)
            if len(indices) <= config.background_samples:
                yield block, indices
                continue
            for i in range(0, len(indices), config.background_samples):
                first = indices[i]
                stop = (indices[i + config.background_samples]
                        if i + config.background_samples < len(indices) else len(block))
                part = block[first:stop]
                yield part, sample_indices(part, fps, config)


def analysis_size(frame: np.ndarray) -> tuple[int, int]:
    """Normalize to the line detector's reference width."""
    h, w = frame.shape[:2]
    return 1280, round(h * 1280 / w)


def prepare(video: Path, rows: list[dict], fps: float, config: CourtConfig,
            workers: int, fallback) -> tuple[list, list]:
    """Decode sparse samples in order and fit a bounded number of blocks."""
    capture = cv2.VideoCapture(str(video))
    pending = deque()
    plans, summaries = [], []

    def collect():
        plan, summary = pending.popleft().result()
        plans.extend(plan)
        summaries.append(summary)

    try:
        with ThreadPoolExecutor(workers) as executor:
            for block, indices in blocks(rows, fps, config):
                images = {}
                for index in range(len(block)):
                    if not capture.grab():
                        raise ValueError('video ended during calibration')
                    if index in indices:
                        ok, frame = capture.retrieve()
                        if not ok:
                            raise ValueError('cannot decode calibration sample')
                        frame = cv2.resize(frame, analysis_size(frame),
                                           interpolation=cv2.INTER_AREA)
                        images[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pending.append(executor.submit(plan_block, block, images, fps,
                                               CourtCalibrator(config, fallback)))
                if len(pending) >= workers:
                    collect()
            while pending:
                collect()
    finally:
        capture.release()
    return plans, summaries


def draw(frame: np.ndarray, result: dict) -> np.ndarray:
    """Overlay accepted court segments and the proposal source."""
    if result['court_trusted']:
        matrix = np.asarray(result['homography'])
        for segment in MODEL_SEGMENTS:
            a, b = project(matrix, np.array(segment))[0].round().astype(int)
            cv2.line(frame, a, b, (70, 240, 100), 2, cv2.LINE_AA)
    label = result['source'] or result['reason']
    text = f"#{result['frame']}  {result['state']}  {label}"
    frame[:42] //= 3
    cv2.putText(frame, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def verify(video: Path, rows: list[dict], plans: list, fps: float,
           config: CourtConfig, preview: Path | None) -> list[dict]:
    """Check every prediction on current pixels and restore source coordinates."""
    capture = cv2.VideoCapture(str(video))
    writer = None
    results = []
    calibrator = CourtCalibrator(config)
    try:
        for row, proposals in zip(rows, plans, strict=True):
            ok, frame = capture.read()
            if not ok:
                raise ValueError('video ended during verification')
            height, width = frame.shape[:2]
            size = analysis_size(frame)
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size,
                              interpolation=cv2.INTER_AREA)
            result = select_frame(gray, row, proposals, calibrator)
            if result['court_trusted']:
                scale = np.array([width, height]) / size
                result['homography'] = (np.diag([*scale, 1]) @ result['homography']).tolist()
                result['keypoints'] = (scale * result['keypoints']).tolist()
            results.append(result)
            if preview:
                if writer is None:
                    writer = cv2.VideoWriter(str(preview), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (width, height))
                    if not writer.isOpened():
                        raise OSError('cannot open preview')
                writer.write(draw(frame, result))
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return results


def calibrate(video_path: Path, camera_run: Path, save_dir: Path | None = None,
              workers: int = 2, preview: bool = False,
              court_model_path: Path | None = None) -> Path:
    """Create a new versioned run without altering camera or detector defaults."""
    if workers < 1:
        raise ValueError('workers must be positive')
    rows, fps, inputs = load_camera(camera_run, video_path)
    config = CourtConfig()
    fallback = None
    if court_model_path:
        fallback = hourglass(court_model_path)
        workers = 1
        inputs += [file_identity(court_model_path),
                   file_identity(court_model_path.parent.parent / 'arguments.pkl')]
    version = 'adaptive-court-v1.1' + ('-dl' if fallback else '')
    params = dict(**asdict(config), fps=fps, workers=workers, preview=preview)
    method = {'components': {'court_detection': {'algorithm': version},
                             'camera_motion': {'algorithm': 'camera-v1.3'}}}
    out = start_run(save_dir, 'court_video', version, 'calibration', [video_path.name],
                    params, inputs=inputs, method=method)
    plans, summaries = prepare(video_path, rows, fps, config, workers, fallback)
    (out / 'blocks.json').write_text(json.dumps(summaries, allow_nan=False) + '\n')
    results = verify(video_path, rows, plans, fps, config,
                     out / 'preview.mp4' if preview else None)
    (out / 'frames.json').write_text(json.dumps(results, allow_nan=False) + '\n')
    finish_run(out, {
        'frames': len(rows),
        'court_frames': sum(r['court_trusted'] for r in results),
        'sources': dict(Counter(r['source'] or r['reason'] for r in results)),
    })
    return out


def main() -> None:
    """Run adaptive calibration after analyze_camera."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video_path', required=True, type=Path)
    parser.add_argument('--camera_run', required=True, type=Path)
    parser.add_argument('--court_model_path', type=Path)
    parser.add_argument('--save_dir', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--preview', action='store_true')
    cv2.setNumThreads(1)
    print(calibrate(**vars(parser.parse_args())))


if __name__ == '__main__':
    main()
