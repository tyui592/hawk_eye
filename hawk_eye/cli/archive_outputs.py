"""Archive legacy outputs without rewriting their contents."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from hawk_eye.experiments.outputs import file_identity
from hawk_eye.paths import ROOT


def inventory(root):
    """Describe regular files and symlinks without following directory links."""
    import os
    rows = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs + files):
            path = Path(directory) / name
            relative = str(path.relative_to(root))
            if path.is_symlink():
                rows.append({'relative_path': relative, 'link': os.readlink(path)})
            elif path.is_file():
                rows.append({'relative_path': relative, **file_identity(path)})
    return sorted(rows, key=lambda row: row['relative_path'])


def archive(root, backup):
    """Move the complete tree and verify file contents and link targets."""
    root, backup = Path(root), Path(backup)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('outputs must be a real directory')
    if backup.exists() or root.resolve() in backup.resolve().parents:
        raise ValueError('backup must be fresh and outside outputs')
    before = inventory(root)
    backup.mkdir(parents=True, exist_ok=False)
    destination = backup / 'outputs'
    root.rename(destination)
    try:
        after = inventory(destination)
        strip_path = lambda rows: [{k: v for k, v in row.items() if k != 'path'} for row in rows]
        if strip_path(before) != strip_path(after):
            raise RuntimeError('archive verification failed')
        root.mkdir()
    except Exception:
        if not root.exists():
            destination.rename(root)
        raise
    record = {'source': str(root), 'destination': str(destination), 'verified': True,
              'entries': before, 'path_mapping_rule': f'{root}/<relative> -> {destination}/<relative>'}
    (backup / 'inventory.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    (root / 'ARCHIVE.md').write_text(
        f'# Archived outputs\n\nPrevious results: `{destination}`\n\n'
        f'Content hashes and path mapping: `{backup / "inventory.json"}`\n'
        '\nNew runs live under `tennis-analysis/<method-version>/<run-id>/`.\n')
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--backup', type=Path, default=ROOT / 'data' / 'output_backups' /
                        datetime.now().strftime('legacy-%Y%m%d-%H%M%S'))
    args = parser.parse_args()
    source = ROOT / 'data' / 'outputs'
    if args.apply:
        result = archive(source, args.backup)
        print(json.dumps({k: v for k, v in result.items() if k != 'entries'}, indent=2))
    else:
        print(f'Would archive {source} to {args.backup / "outputs"}; pass --apply')


if __name__ == '__main__':
    main()
