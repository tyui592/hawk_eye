"""Prepare a self-contained ball-label review page for a short video segment."""

import argparse
import base64
import json
from pathlib import Path

import cv2

from hawk_eye.experiments.outputs import file_identity


def prepare(video, destination, source_id, split, start, count, source_url=None):
    """Extract consecutive frames with no model-generated ground truth."""
    if split not in ('dev', 'eval') or start < 0 or count < 1:
        raise ValueError('invalid split or frame range')
    destination = Path(destination)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError('cannot read source video')
    identity = file_identity(video)
    source_metadata = Path(video).with_name('source.json')
    offset = 0
    if source_metadata.exists():
        metadata = json.loads(source_metadata.read_text())
        if metadata['source_id'] != source_id or metadata['split'] != split:
            raise ValueError('requested source identity or split differs from collection metadata')
        offset = metadata['requested_start_seconds']
    destination.mkdir(parents=True, exist_ok=False)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, embedded = [], []
    try:
        for frame_id in range(start, start + count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('segment exceeds source video')
            h, w = frame.shape[:2]
            # PNG preserves small-ball pixels for manual review and later inference.
            ok, encoded = cv2.imencode('.png', frame)
            if not ok:
                raise RuntimeError('image encoding failed')
            filename = f'{frame_id:08d}.png'
            (destination / filename).write_bytes(encoded.tobytes())
            frames.append({'frame': frame_id, 'file': filename, 'width': w, 'height': h,
                           'source_time_seconds': offset + frame_id / fps,
                           'status': 'unreviewed', 'x': None, 'y': None})
            preview_ok, preview = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not preview_ok:
                raise RuntimeError('preview encoding failed')
            embedded.append(base64.b64encode(preview).decode('ascii'))
    finally:
        cap.release()
    dataset = {'schema_version': 1, 'source_id': source_id, 'split': split,
               'source_url': source_url, 'source': identity, 'fps': fps,
               'source_offset_seconds': offset,
               'reviewer': '', 'frames': frames}
    (destination / 'labels.draft.json').write_text(json.dumps(dataset, indent=2) + '\n')
    template = Path(__file__).with_name('ball_review.html').read_text()
    payload = json.dumps({'labels': dataset, 'images': embedded}).replace('<', '\\u003c')
    (destination / 'review.html').write_text(template.replace('/* REVIEW_DATA */', payload))
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--source_id', required=True, help='original YouTube video ID, shared by all its clips')
    parser.add_argument('--source_url')
    parser.add_argument('--split', choices=['dev', 'eval'], required=True)
    parser.add_argument('--start', type=int, default=0, help='frame offset in the downloaded source file')
    parser.add_argument('--frames', type=int, default=75)
    args = parser.parse_args()
    dataset = prepare(args.video, args.destination, args.source_id, args.split, args.start, args.frames, args.source_url)
    print(f'{args.destination / "review.html"}: {len(dataset["frames"])} unreviewed frames')


if __name__ == '__main__':
    main()
