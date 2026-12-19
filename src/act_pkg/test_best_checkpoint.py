import importlib.util
import tempfile
from pathlib import Path

spec=importlib.util.spec_from_file_location('best_checkpoint',Path(__file__).parent/'act_pkg'/'best_checkpoint.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    for step in (25000,50000,75000,100000):
        p=root/'checkpoints'/f'checkpoint_{step}'/'pretrained_model'
        p.mkdir(parents=True)
        (p/'model.safetensors').write_bytes(b'test')
    (root/'lerobot_training.log').write_text('step=50000 loss=0.25\nstep=100000 loss=0.10\n')
    result=m.select_best(root,1000)
    assert result['winner']['step']==100000
    assert (root/'checkpoints'/'best').resolve().name=='pretrained_model'
    (root/'lerobot_training.log').write_text('INFO Checkpoint policy after step 100000\n')
    result=m.select_best(root,1000)
    assert result['status']=='unavailable'
    assert (root/'checkpoints'/'best').exists()
print('checkpoint tests passed')
