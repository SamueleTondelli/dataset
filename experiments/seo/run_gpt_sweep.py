"""Detached GPT sweep, frozen evaluation and durable completion status."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    status = {'status': 'running', 'started_at': now(), 'pid': os.getpid(),
              'output': str(output), 'phase': 'tune', 'commands': []}

    def persist():
        path = output / 'status.partial.json'
        path.write_text(json.dumps(status, indent=2) + '\n')
        path.replace(output / 'status.json')

    persist()
    try:
        for phase in ['tune', 'evaluate']:
            if phase == 'tune' and (output / 'classifier.json').exists():
                continue
            command = [sys.executable, '-u', str(ROOT / 'experiments/seo/train_gpt.py'),
                       phase, '--output', str(output)]
            status.update(phase=phase)
            status['commands'].append(command)
            persist()
            print(f'{now()} Starting {phase}', flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
        status.update(status='completed', finished_at=now())
        print(f'{now()} GPT sweep and frozen evaluation completed', flush=True)
    except BaseException as error:
        status.update(status='failed', finished_at=now(), error=str(error))
        raise
    finally:
        persist()
        # Logs/status are mutable while the service runs; hash only stable outputs.
        from train_gru import digest, save
        manifest_path = output / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['run_status'] = status['status']
        manifest['outputs'] = {str(p.relative_to(output)): digest(p) for p in output.rglob('*')
            if p.is_file() and p.name not in ['manifest.json', 'status.json', 'sweep.log']}
        save(manifest_path, manifest)


if __name__ == '__main__':
    main()
