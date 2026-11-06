"""Collect a short YouTube source segment with an explicit dataset split."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from hawk_eye.experiments.outputs import file_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True)
    parser.add_argument('--split', choices=['dev', 'eval'], required=True)
    parser.add_argument('--start', type=float, default=60)
    parser.add_argument('--duration', type=float, default=20)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--root', type=Path, default=Path('data/video_sources'))
    args = parser.parse_args()
    if args.start < 0 or args.duration <= 0 or args.height <= 0:
        parser.error('invalid section or resolution')
    import imageio_ffmpeg
    import yt_dlp

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tools_context = tempfile.TemporaryDirectory(prefix='hawk-eye-ffmpeg-')
    tools = Path(tools_context.name)
    (tools / 'ffmpeg').symlink_to(ffmpeg)
    os.environ['PATH'] = str(tools.resolve()) + os.pathsep + os.environ.get('PATH', '')
    with yt_dlp.YoutubeDL({'quiet': True, 'noplaylist': True, 'ffmpeg_location': str(tools)}) as client:
        info = client.extract_info(args.url, download=False)
    source_id = info['id']
    if not source_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in source_id):
        raise ValueError('unsupported source ID')
    for path in args.root.rglob('source.json'):
        old = json.loads(path.read_text())
        if old['source_id'] == source_id and old['split'] != args.split:
            raise ValueError('this original video already belongs to the other split')
    destination = args.root / args.split / source_id
    destination.mkdir(parents=True, exist_ok=False)
    options = {
        'noplaylist': True, 'format': f'bestvideo[height<={args.height}][vcodec^=avc1]/best[height<={args.height}]',
        'outtmpl': str(destination / 'video.%(ext)s'), 'ffmpeg_location': str(tools.resolve()),
        'download_ranges': lambda info, client: [{'start_time': args.start, 'end_time': args.start + args.duration}],
        'force_keyframes_at_cuts': True,
    }
    with yt_dlp.YoutubeDL(options) as client:
        downloaded = client.extract_info(args.url, download=True)
    videos = [p for p in destination.iterdir() if p.suffix in ('.mp4', '.mkv', '.webm')]
    if len(videos) != 1:
        raise RuntimeError('download did not produce exactly one video')
    record = {'source_id': source_id, 'split': args.split, 'url': args.url,
              'title': info['title'], 'source_duration': info.get('duration'),
              'requested_start_seconds': args.start, 'requested_duration_seconds': args.duration,
              'format_id': downloaded.get('format_id'), 'yt_dlp_version': yt_dlp.version.__version__,
              'video': file_identity(videos[0]), 'camera_view_verified': False,
              'status': 'downloaded_pending_visual_review'}
    (destination / 'source.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(destination)


if __name__ == '__main__':
    main()
