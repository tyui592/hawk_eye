"""Create named result directories with reproducible run metadata."""

from datetime import datetime
import inspect
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


from hawk_eye.paths import ROOT


def model_parameters(model, overrides=None):
    """Expand constructor defaults so omitted settings are recorded too."""
    bound = inspect.signature(model).bind_partial(**(overrides or {}))
    bound.apply_defaults()
    return dict(bound.arguments)


def file_identity(path):
    """Record a content hash for an input file."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path), 'size': path.stat().st_size, 'sha256': digest.hexdigest()}


def asset_identity(paths):
    """Hash an ordered input sequence including names and content identities."""
    digest = hashlib.sha256()
    count = 0
    for value in paths:
        path = Path(value)
        row = {'name': path.name, 'sha256': file_identity(path)['sha256']}
        digest.update(json.dumps(row, sort_keys=True).encode() + b'\n')
        count += 1
    return {'asset_count': count, 'assets_sha256': digest.hexdigest()}


def start_run(path, target, method_version, kind, dataset, parameters, *, method=None,
              inputs=None, protocol=None):
    """Create a fresh run; refuse existing directories to protect previous results."""
    now = datetime.now(ZoneInfo('Asia/Seoul'))
    if path is None:
        path = ROOT / 'data' / 'outputs' / 'tennis-analysis' / method_version / f'{target}-{kind}-{now:%Y%m%d-%H%M%S-%f}'
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'], cwd=ROOT, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    metadata = dict(schema_version=2, run_id=path.name, methodology='tennis-analysis',
                    target=target, method_version=method_version, method=method,
                    inputs=inputs or [], metric_protocol=protocol,
                    kind=kind, dataset=dataset, parameters=parameters, command=sys.argv,
                    code_revision=revision, tracked_code_dirty=dirty,
                    started_at=now.isoformat(), status='incomplete')
    metadata['active_components'] = (
        ['court_detection'] if target == 'court_detection' else
        ['ball_detection', 'ball_tracking', 'motion_filter'] if target == 'ball_tracking' else
        list((method or {}).get('components', {})))
    code_files = sorted((ROOT / 'hawk_eye').rglob('*.py')) + sorted((ROOT / 'configs').rglob('*.json'))
    source_hash = hashlib.sha256()
    for code_file in code_files:
        source_hash.update(str(code_file.relative_to(ROOT)).encode() + b'\0' + code_file.read_bytes() + b'\0')
    metadata['source_tree_sha256'] = source_hash.hexdigest()
    diff = subprocess.run(['git', 'diff', 'HEAD', '--binary'], cwd=ROOT, capture_output=True, text=True)
    metadata['tracked_diff_sha256'] = hashlib.sha256(diff.stdout.encode()).hexdigest() if diff.returncode == 0 else None
    (path / 'manifest.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + '\n')
    return path


def finish_run(path, summary=None):
    """Mark a run complete only after its artifacts have been saved."""
    manifest = Path(path) / 'manifest.json'
    metadata = json.loads(manifest.read_text())
    metadata.update(status='complete', finished_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())
    if summary is not None:
        metadata['summary'] = summary
    manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + '\n')
