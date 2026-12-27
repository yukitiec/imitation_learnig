"""Action-only offline replay for force-dreaming ACT checkpoints.

This evaluates the saved ACT policy, NOT the auxiliary force prediction head.
"""
from __future__ import annotations
import argparse
import tempfile
import subprocess
import sys
from pathlib import Path
import yaml
from .step7_config import load_yaml
from .evaluation_config import configure_act_evaluation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner dream-evaluate')
    parser.add_argument('--config', required=True)
    parser.add_argument('--wrench-only', action='store_true', help='Only run teacher-conditioned wrench diagnostics')
    parser.add_argument('--skip-wrench', action='store_true', help='Only run action evaluation')
    parser.add_argument('--dataset-config', default='/workspace/src/touch_pkg/config/dataset_force_act.yaml')
    args = parser.parse_args(argv)
    evaluation = load_yaml(args.config)
    dataset = load_yaml(args.dataset_config)
    resolved = configure_act_evaluation(evaluation, dataset, force_dreaming=True)
    checkpoint = Path(resolved['evaluation']['checkpoints'][0]).expanduser().resolve()
    numbered = checkpoint.parent if checkpoint.name == 'pretrained_model' else checkpoint
    # Ensure auxiliary head exists for this checkpoint, even though it is not evaluated.
    if not (numbered/'force_dream_head.pt').is_file():
        raise FileNotFoundError(f'Force-dreaming checkpoint lacks force head: {numbered}')
    if args.wrench_only and args.skip_wrench:
        parser.error('--wrench-only and --skip-wrench are mutually exclusive')
    if not args.skip_wrench:
        if not args.wrench_only:
            # Independent process releases all wrench model tensors before action replay.
            command=[sys.executable,'-m','touch_pkg.runner','dream-evaluate',
                     '--config',args.config,'--dataset-config',args.dataset_config,'--wrench-only']
            subprocess.run(command,check=True)
        else:
            from .evaluation_wrench import run_wrench_diagnostic
            path = run_wrench_diagnostic(resolved, dataset)
            print(f'[touch_pkg] Teacher-conditioned wrench diagnostics: {path}')
    if args.wrench_only:
        return
    with tempfile.TemporaryDirectory(prefix='touch_dream_evaluation_') as directory:
        path = Path(directory)/'evaluate_act.yaml'
        path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding='utf-8')
        from act_pkg.evaluate_act import evaluate
        evaluate(str(path))


if __name__ == '__main__':
    main()
