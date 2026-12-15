"""Single source of truth for ACT-generated augmentation in Touch steps 7/8."""
from __future__ import annotations
import json
import re
from pathlib import Path

PATTERN = re.compile(r'^episode_(\d+)$')


def expand(ranges):
    result = set()
    for pair in ranges:
        if len(pair) != 2:
            raise ValueError(f'Invalid episode range {pair}')
        lo, hi = map(int, pair)
        if lo < 0 or hi < lo:
            raise ValueError(f'Invalid episode range {pair}')
        result.update(range(lo, hi + 1))
    return result


def resolve(config, *, split='train', require_prepared=True):
    """Return sorted raw episode names, including validated augmented training copies.

    Accepts step7 converter config (dataset.splits) or step8 config
    (dataset.episode_ranges plus optional dataset.split_config).
    """
    data = config['dataset']
    splits = data.get('splits')
    if splits is None:
        # Step 8 may refer to the Step 7 split YAML for validation provenance.
        split_path = data.get('split_config')
        if not split_path:
            raise ValueError('Step 8 requires dataset.split_config pointing to dataset_force_act.yaml')
        import yaml
        with Path(split_path).open(encoding='utf-8') as stream:
            split_config = yaml.safe_load(stream)['dataset']
        splits = split_config['splits']
        data = {**split_config, **data}
        if 'include_augmented_training' not in data:
            data = {**data, 'include_augmented_training': split_config.get('include_augmented_training', False)}
    train = expand(splits['train']['ranges'])
    validation = expand(splits['validation']['ranges'])
    if train & validation:
        raise ValueError('Train/validation episode overlap')
    chosen = set(train if split == 'train' else validation)
    if split == 'train' and data.get('include_augmented_training', False):
        root = Path(data['raw_root']).expanduser()
        manifest_path = root / 'augmentation_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        sources = set()
        for name in manifest['training_source_episodes']:
            match = PATTERN.fullmatch(name)
            if match is None:
                raise ValueError(f'Invalid augmentation source {name}')
            sources.add(int(match.group(1)))
        if not sources or not sources <= train or sources & validation:
            raise ValueError('Augmentation sources do not match training split')
        augmented = [int(i) for i in manifest['augmented_episode_indices']]
        if len(set(augmented)) != len(augmented):
            raise ValueError('Duplicate augmented indices')
        if set(augmented) & (train | validation):
            raise ValueError('Augmented IDs overlap original splits')
        for index in augmented:
            name = f'episode_{index:06d}'
            info = json.loads((root / name / 'augmentation.json').read_text(encoding='utf-8'))
            if info.get('source_episode') not in manifest['training_source_episodes']:
                raise ValueError(f'Invalid lineage for {name}')
            chosen.add(index)
    root = Path(data['raw_root']).expanduser()
    prepared = Path(data['prepared_root']).expanduser()
    names = [f'episode_{i:06d}' for i in sorted(chosen)]
    for name in names:
        if not (root / name / 'data.csv').is_file():
            raise FileNotFoundError(root / name / 'data.csv')
        if require_prepared and not (prepared / f'{name}.npz').is_file():
            raise FileNotFoundError(prepared / f'{name}.npz')
    return names


def verify_lerobot_order(names, converted_root):
    """Require explicit source order from conversion report to avoid F/T misalignment."""
    path = Path(converted_root) / 'conversion_report.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing conversion report for episode order: {path}')
    report = json.loads(path.read_text(encoding='utf-8'))
    entries = report.get('episodes', [])
    ordered = [entry.get('episode', entry.get('name')) for entry in entries]
    if ordered != names:
        raise ValueError(f'LeRobot episode order mismatch. Converted: {ordered}; resolved: {names}')
    info = json.loads((Path(converted_root) / 'meta' / 'info.json').read_text(encoding='utf-8'))
    if int(info['total_episodes']) != len(names):
        raise ValueError('LeRobot episode count mismatch')
    return names
