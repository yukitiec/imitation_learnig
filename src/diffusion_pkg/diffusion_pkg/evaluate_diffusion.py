"""Sequential isolated evaluation: original metrics, teacher-forced, chunked replay."""
from __future__ import annotations
import argparse,subprocess,sys

def evaluate(config_path):
    for module in ('diffusion_pkg.evaluate_diffusion_legacy','diffusion_pkg.evaluate_diffusion_protocols'):
        subprocess.run([sys.executable,'-m',module,'--config',str(config_path)],check=True)

def main(argv=None):
    parser=argparse.ArgumentParser(prog='diffusion_runner evaluate')
    parser.add_argument('--config',required=True)
    args=parser.parse_args(argv)
    evaluate(args.config)

if __name__=='__main__':
	main()
