"""Evaluate one final PER checkpoint using the experiment's shared evaluator."""
from pathlib import Path
import argparse
import json
import sys

PACKAGE = Path(__file__).resolve().parents[1]
TRAIN = PACKAGE/'02_CODE_TRAIN'
RESULTS = PACKAGE/'01_KET_QUA'
sys.path.insert(0, str(TRAIN))
import run_relu_ablation as experiment

CHECKPOINTS = {
    'dqn': 'dqn_final_model.pth',
    'safety': 'safety_final_model.pth',
    'safety_bfs': 'safety_bfs_final_model.pth',
    'hybrid': 'hybrid_final_model.pth',
}

def evaluate(model):
    parser = argparse.ArgumentParser(description=f'Evaluate final checkpoint: {model}')
    parser.add_argument('--output-dir', type=Path,
        default=Path(__file__).resolve().parent/'generated_results'/model)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    out.mkdir(parents=True)
    config = json.loads((RESULTS/'Du_lieu_nguon'/'experiment_config.json').read_text(encoding='utf-8'))
    config['maps_file'] = str(TRAIN/'results'/'maps_100_random.csv')
    config['smoke_test'] = False
    experiment.evaluate_model(model, RESULTS/'checkpoints'/CHECKPOINTS[model], config, out,
                              checkpoint='final', capture=True)

if __name__ == '__main__':
    raise SystemExit('Run one of test_dqn_per.py, test_safety_per.py, test_safety_bfs_per.py, test_hybrid_per.py')
