from __future__ import annotations
import argparse
import importlib
from collections.abc import Sequence
COMMANDS={
    "convert":"diffusion_pkg.dataset_converter",
    "force-convert":"diffusion_pkg.force_dataset_converter",
    "train":"diffusion_pkg.train_diffusion",
    "dream-train":"diffusion_pkg.train_force_dreaming",
    "evaluate":"diffusion_pkg.evaluate_diffusion",
    "infer":"diffusion_pkg.inference_node"
}

def main(argv:Sequence[str]|None=None)->None:
 p=argparse.ArgumentParser(prog="diffusion_runner")
 p.add_argument("command",choices=tuple(COMMANDS)) 
 a,r=p.parse_known_args(argv)
 r=r[1:] if r[:1]==["--"] else r; module=importlib.import_module(COMMANDS[a.command])
 entry=getattr(module,"main",None)
 if not callable(entry): 
    raise RuntimeError(f"{COMMANDS[a.command]} has no callable main")
 entry(list(r))

if __name__=="__main__":
    main()
