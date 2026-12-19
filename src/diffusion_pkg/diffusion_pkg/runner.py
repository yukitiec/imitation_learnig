"""Diffusion command routing; ROS dependencies imported only when needed."""
from __future__ import annotations
import argparse
import importlib
from collections.abc import Sequence
COMMANDS = {
    'convert':'diffusion_pkg.dataset_converter',
    'force-convert':'diffusion_pkg.force_dataset_converter',
    'train':'diffusion_pkg.train_diffusion',
    'dream-train':'diffusion_pkg.train_force_dreaming',
    'evaluate':'diffusion_pkg.evaluate_diffusion',
    'wrench-evaluate':'diffusion_pkg.evaluate_force_dreaming_wrench',
    'infer':'diffusion_pkg.inference_node',
}
def main(argv:Sequence[str]|None=None)->None:
    parser=argparse.ArgumentParser(prog='diffusion_runner')
    parser.add_argument('command',choices=tuple(COMMANDS))
    args,rest=parser.parse_known_args(argv)
    if rest[:1]==['--']:rest=rest[1:]
    module=importlib.import_module(COMMANDS[args.command])
    entry=getattr(module,'main',None)
    if not callable(entry):raise RuntimeError(f'{COMMANDS[args.command]} has no callable main')
    entry(list(rest))
if __name__=='__main__':main()
