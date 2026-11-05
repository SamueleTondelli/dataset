"""Detached-service entry point: sweep, frozen evaluation, and durable status."""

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
        temporary = output / 'status.partial.json'
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(output / 'status.json')

    persist()
    try:
        for phase in ['tune', 'evaluate']:
            # Re-running a failed evaluation never reselects or retrains a winner.
            if phase == 'tune' and (output / 'classifier.json').exists():
                continue
            command = [sys.executable, '-u', str(ROOT / 'experiments/seo/train_gru.py'),
                       phase, '--output', str(output)]
            status.update(phase=phase)
            status['commands'].append(command)
            persist()
            print(f'{now()} Starting {phase}', flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
        status.update(status='completed', finished_at=now())
        print(f'{now()} Sweep and frozen evaluation completed', flush=True)
    except BaseException as error:
        status.update(status='failed', finished_at=now(), error=str(error))
        raise
    finally:
        persist()


if __name__ == '__main__':
    main()
