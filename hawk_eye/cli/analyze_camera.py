"""Analyze camera motion and shot boundaries in a recorded video."""

import argparse
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from hawk_eye.experiments.outputs import file_identity, finish_run, start_run
from hawk_eye.models.court_detector.classical import ClassicalCourtDetector
from hawk_eye.pipelines.camera import CameraConfig, classify_segments, observe_frames


def read_frames(capture: cv2.VideoCapture, limit: int | None) -> Iterator[np.ndarray]:
    """Read frames until EOF or the requested prefix ends."""
    index = 0
    while limit is None or index < limit:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame
        index += 1


def render_preview(source: Path, destination: Path, rows: list[dict], fps: float) -> None:
    """Overlay the diagnosis in a second pass without storing the decoded video."""
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        for row in rows:
            ok, frame = capture.read()
            if not ok:
                raise ValueError('preview ended before the analysis')
            if writer is None:
                size = (960, 2 * round(480 * frame.shape[0] / frame.shape[1]))
                writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*'mp4v'),
                                         fps, size)
                if not writer.isOpened():
                    raise OSError('cannot open video writer')
            image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            image[:70] = image[:70] // 4
            label = f"#{row['frame']}   Shot {row['shot']}   {row['state']}"
            if row['cut']:
                label += '   CUT'
            detail = (f"Motion {row['motion_state']}   Support {row['reliable_fraction']:.0%}"
                      f"   Drift {row['span']:.1f}px   Zoom span {row['zoom_span']:.1%}")
            cv2.putText(image, label, (15, 27), cv2.FONT_HERSHEY_SIMPLEX,
                        0.72, (100, 230, 255), 2, cv2.LINE_AA)
            cv2.putText(image, detail, (15, 56), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (245, 245, 245), 1, cv2.LINE_AA)
            writer.write(image)
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def analyze(video_path: Path, save_dir: Path | None = None,
            max_frames: int | None = None, preview: bool = False) -> Path:
    """Save per-frame measurements and half-open state intervals."""
    if max_frames is not None and max_frames <= 0:
        raise ValueError('max_frames must be positive')
    config = CameraConfig()
    identity = file_identity(video_path)
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f'cannot open {video_path}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        params = dict(**asdict(config), fps=fps, max_frames=max_frames, preview=preview)
        components = {'camera_motion': {'algorithm': 'lk-ransac-v1'},
                      'court_detection': {'algorithm': 'classical-v3'}}
        out = start_run(save_dir, 'camera', 'camera-v1.3', 'analysis', [video_path.name],
                        params, inputs=[identity], method={'components': components})
        rows = observe_frames(read_frames(capture, max_frames), fps,
                              ClassicalCourtDetector(), config)
    finally:
        capture.release()
    segments = classify_segments(rows, fps, config)
    for name, data in [('frames', rows), ('segments', segments)]:
        (out / f'{name}.json').write_text(json.dumps(data, allow_nan=False) + '\n')
    if preview:
        render_preview(video_path, out / 'preview.mp4', rows, fps)
    summary = dict(frames=len(rows), cuts=rows[-1]['shot'], segments=len(segments),
                   state_counts=dict(Counter(r['state'] for r in rows)),
                   motion_counts=dict(Counter(r['motion_state'] for r in rows)))
    finish_run(out, summary)
    return out


def main() -> None:
    """Run offline camera analysis with optional annotated preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video_path', type=Path, required=True)
    parser.add_argument('--save_dir', type=Path)
    parser.add_argument('--max_frames', type=int)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(analyze(**vars(args)))


if __name__ == '__main__':
    main()
