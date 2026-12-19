"""Diffusion CLI with lazy imports for training and ROS-free evaluation."""
from __future__ import annotations
import argparse
import importlib
from collections.abc import Sequence

COMMANDS={
    'convert':'diffusion_pkg.dataset_converter',
    'force-convert':'diffusion_pkg.force_dataset_converter',
    'train':'diffusion_pkg.train_diffusion',
    'dream-train':'diffusion_pkg.train_force_dreaming',
    'evaluate':'diffusion_pkg.evaluate_diffusion',
    'infer':'diffusion_pkg.inference_node',
}


def main(argv:Sequence[str]|None=None)->None:
    parser=argparse.ArgumentParser(prog='diffusion_runner')
    parser.add_argument('command',choices=tuple(COMMANDS))
    args,remainder=parser.parse_known_args(argv)
    if remainder[:1]==['--']: remainder=remainder[1:]
    module=importlib.import_module(COMMANDS[args.command])
    entry=getattr(module,'main',None)
    if not callable(entry): raise RuntimeError(f'{COMMANDS[args.command]} has no callable main')
    entry(list(remainder))

if __name__=='__main__': main()
