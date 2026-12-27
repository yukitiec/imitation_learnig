from __future__ import annotations
import argparse, importlib

COMMANDS={'convert':'diffusion_pkg.dataset_converter','force-convert':'diffusion_pkg.force_dataset_converter','train':'diffusion_pkg.train_diffusion','dream-train':'diffusion_pkg.train_force_dreaming','evaluate':'diffusion_pkg.evaluate_diffusion','wrench-evaluate':'diffusion_pkg.evaluate_force_dreaming_wrench','infer':'diffusion_pkg.inference_node'}

def main(argv=None):
 p=argparse.ArgumentParser(prog='diffusion_runner');p.add_argument('command',choices=tuple(COMMANDS));a,rest=p.parse_known_args(argv)
 if rest[:1]==['--']:rest=rest[1:]
 m=importlib.import_module(COMMANDS[a.command]);m.main(rest)

if __name__=='__main__':
	main()
