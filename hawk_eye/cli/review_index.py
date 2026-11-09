"""List annotation segments and their exported review state."""

import argparse
from collections import Counter
import html
import json
from pathlib import Path


def build_index(root):
    """Link clean review pages without displaying model predictions."""
    root = Path(root)
    sections = {'dev': [], 'eval': []}
    for path in sorted(root.rglob('labels.draft.json')):
        draft = json.loads(path.read_text())
        reviewed = path.with_name('labels.json')
        labels = json.loads(reviewed.read_text()) if reviewed.exists() else draft
        counts = Counter(f['status'] for f in labels['frames'])
        first, last = draft['frames'][0], draft['frames'][-1]
        start = first.get('source_time_seconds', first['frame'] / draft['fps'])
        end = last.get('source_time_seconds', last['frame'] / draft['fps']) + 1 / draft['fps']
        url = path.with_name('review.html').relative_to(root).as_posix()
        title = f'{draft["source_id"]} · 원본 {start:.2f}–{end:.2f}초 · {len(draft["frames"])}장'
        state = (f'JSON 저장됨: 공 {counts["visible"]}, 없음 {counts["absent"]}, '
                 f'판단 불가 {counts["uncertain"]}, 미검토 {counts["unreviewed"]}'
                 if reviewed.exists() else '검토 JSON 대기')
        sections[draft['split']].append(f'<li><a href="{html.escape(url, quote=True)}">{html.escape(title)}</a>'
                                        f'<p>{html.escape(state)}</p></li>')
    return ('<!doctype html><html lang="ko"><meta charset="utf-8"><title>공 정답 검토 목록</title>'
            '<style>body{max-width:1000px;margin:40px auto;padding:16px;font:17px system-ui;line-height:1.7}'
            'li{margin:18px 0}p{color:#536477}a{color:#1261a0}</style>'
            '<h1>공 정답 검토 목록</h1><p>프레임별 공 중심을 클릭하고, 공 없음과 판단 불가를 구분하세요. '
            '검토자를 입력하고 JSON을 내려받아야 평가에 반영됩니다. 브라우저 임시 저장만으로는 목록이 갱신되지 않습니다.</p>'
            '<h2>개발용: 지금 검토</h2><ul>' + ''.join(sections['dev']) + '</ul>'
            '<h2>평가용: 개발 설정 고정 후 확인</h2><p>원본 영상 단위로 개발용과 분리되어 있습니다. '
            '모델 설정 선택에는 사용하지 않습니다.</p><ul>' + ''.join(sections['eval']) + '</ul></html>')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('data/ball_review'))
    args = parser.parse_args()
    output = args.root / 'index.html'
    output.write_text(build_index(args.root))
    print(output)


if __name__ == '__main__':
    main()
