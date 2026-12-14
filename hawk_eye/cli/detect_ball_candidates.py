"""Generate candidate observations from completed camera and court runs."""

import argparse
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from hawk_eye.cli.analyze_camera import read_frames
from hawk_eye.cli.calibrate_court import load_camera
from hawk_eye.experiments.outputs import file_identity, finish_run, start_run
from hawk_eye.pipelines.ball_candidates import CandidateConfig, generate


def load_courts(run: Path, inputs: list[dict], rows: list[dict]) -> list[dict]:
    """Require the exact video and camera files used by Phase 2."""
    manifest = json.loads((run / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['target'] != 'court_video'
            or manifest['method_version'] not in (
                'adaptive-court-v1.1', 'adaptive-court-v1.1-dl')):
        raise ValueError('expected a completed Phase 2 court run')
    if ([item['sha256'] for item in manifest['inputs'][:3]]
            != [item['sha256'] for item in inputs]):
        raise ValueError('court run belongs to another video or camera run')
    courts = json.loads((run / 'frames.json').read_text())
    if len(courts) != len(rows) or manifest['summary']['frames'] != len(rows):
        raise ValueError('court frame count mismatch')
    for row, court in zip(rows, courts):
        if any(row[key] != court[key] for key in ('frame', 'shot', 'state')):
            raise ValueError('court sequence mismatch')
        if court['court_trusted']:
            points = np.asarray(court['keypoints'], dtype=float)
            if points.shape != (14, 2) or not np.isfinite(points).all():
                raise ValueError('invalid court points')
    return courts


def hourglass(path: Path) -> tuple[Callable[[list[np.ndarray]], np.ndarray], int]:
    """Load a trusted ball model and expose its last-channel heatmap."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for Hourglass proposals')
    from hawk_eye.models import get_model
    from hawk_eye.utils.misc import load_pickle, to_inputs

    args = load_pickle(path.parent.parent / 'arguments.pkl')
    if args.task != 'ball' or args.num_class != 1:
        raise ValueError('expected a single-class ball model')
    model, _, _ = get_model(args, torch.device('cuda'))
    model.load_state_dict(torch.load(path, map_location='cuda', weights_only=True))
    model.eval()

    @torch.inference_mode()
    def predict(frames: list[np.ndarray]) -> np.ndarray:
        inputs = [to_inputs(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), args.imsize)
                  for frame in frames]
        batch = torch.cat([item['image'] for item in inputs], dim=1)
        return model(batch.cuda())[0, -1, 0].sigmoid().cpu().numpy()

    return predict, getattr(args, 'num_seq', 1)


def draw(image: np.ndarray, row: dict) -> np.ndarray:
    """Show the five leading observations without drawing a trajectory."""
    frame = image.copy()
    label = f"#{row['frame']}  {row['state']}   candidates: {len(row['candidates'])}"
    cv2.putText(frame, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 1, cv2.LINE_AA)
    for rank, point in enumerate(row['candidates'][:5], 1):
        x, y = round(point['x']), round(point['y'])
        color = (75, 255, 90) if rank == 1 else (0, 200, 255)
        cv2.circle(frame, (x, y), 11, color, 2, cv2.LINE_AA)
        cv2.putText(frame, str(rank), (x + 12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
    return frame


def detect(video_path: Path, camera_run: Path, court_run: Path,
           save_dir: Path | None = None, ball_model_path: Path | None = None,
           preview: bool = False, top_k: int = 10, workers: int = 3) -> Path:
    """Save the ranked observations, evidence and input identities."""
    if not 1 <= top_k <= 100:
        raise ValueError('top_k must be between 1 and 100')
    if workers < 1:
        raise ValueError('workers must be positive')
    rows, fps, inputs = load_camera(camera_run, video_path)
    courts = load_courts(court_run, inputs, rows)
    inputs.extend(file_identity(court_run / name)
                  for name in ('manifest.json', 'frames.json'))
    config = CandidateConfig(top_k=top_k)
    predict, num_seq = None, 1
    if ball_model_path:
        predict, num_seq = hourglass(ball_model_path)
        inputs += [file_identity(ball_model_path),
                   file_identity(ball_model_path.parent.parent / 'arguments.pkl')]
    version = 'adaptive-ball-v1' + ('-dl' if predict else '')
    method = {'components': {'ball_detection': {'algorithm': version}}}
    parameters = dict(**asdict(config), fps=fps, num_seq=num_seq,
                      preview=preview, workers=workers)
    out = start_run(save_dir, 'ball_candidates', version, 'proposals',
                    [video_path.name], parameters, method=method, inputs=inputs)
    capture = cv2.VideoCapture(str(video_path))
    writer = None
    counts, sources = Counter(), Counter()
    try:
        frames = read_frames(capture, len(rows))
        stream = generate(frames, rows, courts, fps, config, predict, num_seq, workers)
        with (out / 'frames.json').open('w') as output:
            output.write('[')
            for frame, result in stream:
                if result['frame']:
                    output.write(',\n')
                json.dump(result, output, allow_nan=False)
                counts[len(result['candidates'])] += 1
                for candidate in result['candidates']:
                    sources.update(candidate['sources'].keys())
                if preview:
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(out / 'preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                            fps, frame.shape[1::-1])
                        if not writer.isOpened():
                            raise OSError('cannot open preview')
                    writer.write(draw(frame, result))
            output.write(']\n')
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    finish_run(out, dict(frames=len(rows), candidate_counts=dict(counts),
                         sources=dict(sources)))
    return out


def main() -> None:
    """Run Phase 3 without selecting a final ball track."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video_path', type=Path, required=True)
    parser.add_argument('--camera_run', type=Path, required=True)
    parser.add_argument('--court_run', type=Path, required=True)
    parser.add_argument('--ball_model_path', type=Path)
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--save_dir', type=Path)
    cv2.setNumThreads(1)
    print(detect(**vars(parser.parse_args())))


if __name__ == '__main__':
    main()
