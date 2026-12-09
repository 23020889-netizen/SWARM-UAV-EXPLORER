"""Launch the latest 800-episode PER training configuration for safety_bfs."""
from pathlib import Path
import argparse
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODEL = 'safety_bfs'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=HERE/'runs'/f'safety_bfs_per_800_seed42')
    args = parser.parse_args()
    command = [sys.executable, str(HERE/'run_relu_ablation.py'), '--models', MODEL,
               '--epsilon-hold', '100', '--replay', 'per', '--output-dir', str(args.output_dir)]
    subprocess.run(command, cwd=HERE, check=True)

if __name__ == '__main__':
    main()
