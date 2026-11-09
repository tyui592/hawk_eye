"""Build a component-aware comparison table from completed runs."""

import argparse
import json
from pathlib import Path

from hawk_eye.paths import ROOT
from hawk_eye.evaluation.ball_locations import improvement


def comparison_key(manifest):
    """Require identical inputs, scope and metric before comparing rates."""
    return json.dumps({key: manifest.get(key) for key in
                       ('target', 'dataset', 'inputs', 'metric_protocol')}, sort_keys=True)


def build_table(root):
    """Render complete schema-v2 runs; never invent missing metrics."""
    manifests = []
    for path in sorted(Path(root).rglob('manifest.json')):
        row = json.loads(path.read_text())
        if row.get('schema_version') == 2 and row.get('status') == 'complete':
            manifests.append((path, row))
    lines = ['# Method comparison', '',
             'Only identical input identities, evaluation scope and protocols are comparable.', '',
             '| Run / settings | Method | Court | Gate policy | Ball detection | Ball tracking | Motion | Scope | Dataset / labels | Correct | Wrong | Miss | Court recall | Court precision | Tracked frames | Gate accepted | FPS |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    groups = {}
    for path, row in manifests:
        method = row.get('method') or {}
        components = method.get('components', {})
        algorithms = [components.get(k, {}).get('algorithm', 'unrecorded') for k in
                      ('court_detection', 'ball_detection', 'ball_tracking', 'motion_filter')]
        active = row.get('active_components', [])
        for i, key in enumerate(('court_detection', 'ball_detection', 'ball_tracking', 'motion_filter')):
            if key not in active:
                algorithms[i] += ' (not run)'
        summary = row.get('summary', {})
        locations = summary.get('locations', {})
        group_key = comparison_key(row)
        groups.setdefault(group_key, len(groups) + 1)
        def percent(key):
            value = locations.get(key)
            return f'{100 * value:.2f}%' if value is not None else '—'
        fps = summary.get('frames_per_second')
        input_ids = ', '.join(i.get('sha256', '')[:12] for i in row.get('inputs', []))
        gate_policy = method.get('runtime', {}).get('court_gate_policy', 'strict-v1')
        if 'court_detection' not in active or algorithms[0] == 'disabled':
            gate_policy = 'not run'
        cells = [f'[{row["run_id"]}]({path.resolve().as_uri()})', row['method_version'],
                 algorithms[0], gate_policy, *algorithms[1:],
                 f'{row["target"]} / group {groups[group_key]}', input_ids or 'unrecorded',
                 percent('correct_rate'), percent('wrong_rate'), percent('miss_rate'),
                 f'{summary["recall"]:.4f}' if row['target'] == 'court_detection' and 'recall' in summary else '—',
                 f'{summary["precision"]:.4f}' if row['target'] == 'court_detection' and 'precision' in summary else '—',
                 summary.get('tracked', '—'), summary.get('court_frames', '—'),
                 f'{fps:.1f}' if fps is not None else '—']
        lines.append('| ' + ' | '.join(str(c).replace('|', '\\|') for c in cells) + ' |')
    if not manifests:
        lines.extend(['', 'No completed runs yet. Unreviewed data has no accuracy metrics.'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT / 'data' / 'outputs' / 'tennis-analysis')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--candidate', type=Path)
    args = parser.parse_args()
    table = build_table(args.root)
    if bool(args.baseline) != bool(args.candidate):
        parser.error('baseline and candidate are required together')
    if args.baseline:
        baseline = json.loads((args.baseline / 'manifest.json').read_text())
        candidate = json.loads((args.candidate / 'manifest.json').read_text())
        if any(m.get('status') != 'complete' for m in (baseline, candidate)):
            parser.error('only completed runs can be compared')
        if not baseline.get('inputs') or not baseline.get('metric_protocol'):
            parser.error('comparison requires input identities and a metric protocol')
        if comparison_key(baseline) != comparison_key(candidate):
            parser.error('input identities, scope or metric protocol differ')
        if any('locations' not in m.get('summary', {}) for m in (baseline, candidate)):
            parser.error('target check requires reviewed ball-location metrics')
        result = improvement(baseline['summary']['locations'], candidate['summary']['locations'])
        table += '\nTarget check:\n\n```json\n' + json.dumps(result, indent=2) + '\n```\n'
    if args.output:
        args.output.write_text(table)
    else:
        print(table)


if __name__ == '__main__':
    main()
