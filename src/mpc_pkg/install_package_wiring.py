"""Patch an existing ament_python setup.py to register IBVS nodes and launch files."""
from pathlib import Path
import ast
import sys
p=Path(sys.argv[1] if len(sys.argv)>1 else 'setup.py')
s=p.read_text()
if 'ibvs_tracking_node = mpc_pkg.tracking_node:main' in s:
    print('IBVS entry points already installed');sys.exit(0)
needle="'console_scripts': ["
if needle not in s:
    needle='"console_scripts": ['
if needle not in s:raise SystemExit('Unknown setup.py console_scripts structure; edit manually')
s=s.replace(needle,needle+"\n            'ibvs_tracking_node = mpc_pkg.tracking_node:main',\n            'ibvs_display_node = mpc_pkg.display_node:main',",1)
# Include launch data only if setup.py already uses data_files list
if "('share/mpc_pkg/launch'" not in s:
    marker='data_files=['
    if marker not in s:raise SystemExit('No data_files=[ found; edit manually')
    if 'from glob import glob' not in s:s='from glob import glob\n'+s
    s=s.replace(marker,marker+"\n        ('share/mpc_pkg/launch', glob('launch/*.launch.py')),\n        ('share/mpc_pkg/config', glob('config/*.yaml')),",1)
ast.parse(s)
backup=p.with_suffix('.py.ibvs_backup')
if backup.exists():raise SystemExit('Backup exists; refusing to overwrite')
backup.write_text(p.read_text());p.write_text(s)
print('Patched',p,'backup',backup)
