"""Forward legacy teacher commands to the native ReChorus teacher entry point."""
import subprocess
import sys
from pathlib import Path


def main():
    arguments = sys.argv[1:]
    for old, new in [('--output', '--model_path'), ('--seed', '--random_seed')]:
        arguments = [new if argument == old else argument for argument in arguments]
    return subprocess.call([sys.executable, str(Path(__file__).with_name('main.py')),
                            '--model_name', 'SimRecTeacher', *arguments])


if __name__ == '__main__':
    raise SystemExit(main())
