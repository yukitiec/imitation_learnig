"""Validate Touch evaluation and construct ACT-compatible evaluation settings."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from act_pkg.evaluation_references import ReferenceSettings

EXPECTED_STATE_DIM = 12


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be a YAML mapping')
    return value


def validation_root(document: dict[str, Any]) -> Path:
    dataset = require_mapping(document.get('dataset'), 'dataset')
    splits = require_mapping(dataset.get('splits'), 'dataset.splits')
    validation = require_mapping(splits.get('validation'), 'dataset.splits.validation')
    return Path(validation['output_root']).expanduser().resolve()


def validation_ranges(document: dict[str, Any]) -> list[list[int]]:
    dataset = require_mapping(document.get('dataset'), 'dataset')
    splits = require_mapping(dataset.get('splits'), 'dataset.splits')
    validation = require_mapping(splits.get('validation'), 'dataset.splits.validation')
    ranges = validation.get('ranges')
    if not isinstance(ranges, list) or not ranges:
        raise ValueError('dataset.splits.validation.ranges must be nonempty')
    return ranges


def verify_force_dataset(root: Path) -> None:
    path = root/'meta'/'info.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing force validation dataset: {path}')
    info = json.loads(path.read_text(encoding='utf-8'))
    if info.get('features', {}).get('observation.state', {}).get('shape') != [12]:
        raise ValueError('Force validation requires observation.state shape [12]')
    if int(info.get('total_episodes', 0)) != 24:
        raise ValueError('This evaluation requires exactly 24 held-out episodes')


def verify_raw_episode_mapping(document: dict[str, Any]) -> list[Path]:
    dataset = require_mapping(document.get('dataset'), 'dataset')
    raw_root = Path(dataset['raw_root']).expanduser().resolve()
    ranges = validation_ranges(document)
    selected = []
    for directory in sorted(raw_root.glob('episode_*')):
        if directory.is_dir() and directory.name[8:].isdigit():
            index = int(directory.name[8:])
            if any(int(a) <= index <= int(b) for a, b in ranges):
                selected.append(directory)
    expected = [raw_root/f'episode_{index:06d}' for index in range(101, 125)]
    if selected != expected:
        raise ValueError('Validation ranges must resolve to episodes 101-124 in order')
    for directory in selected:
        if not (directory/'data.csv').is_file():
            raise FileNotFoundError(directory/'data.csv')
    return selected


def configure_act_evaluation(evaluation_document: dict[str, Any],
                             dataset_document: dict[str, Any],
                             *, force_dreaming: bool = False) -> dict[str, Any]:
    """Build an ACT evaluator configuration without changing the user's YAML."""
    dataset = require_mapping(evaluation_document.get('dataset'), 'evaluation.dataset')
    settings = dict(require_mapping(evaluation_document.get('evaluation'), 'evaluation'))
    root = validation_root(dataset_document)
    if Path(dataset['root']).expanduser().resolve() != root:
        raise ValueError('Evaluation dataset root differs from force validation split')
    verify_force_dataset(root)
    verify_raw_episode_mapping(dataset_document)
    references = ReferenceSettings.from_mapping(settings.get('references'))
    settings['references'] = dict(references.__dict__)
    settings.setdefault('execution_steps', 8)
    if int(settings['execution_steps']) < 1:
        raise ValueError('execution_steps must be positive')
    if 'positions_csv' not in settings:
        raise ValueError('evaluation.positions_csv is required for 12 subsettings')
    if 'hit_csv' not in settings:
        settings['hit_csv'] = str(Path(dataset['raw_root'])/'image_frame_index.csv')
    if force_dreaming:
        # Action-only ACTPolicy evaluation does not run the auxiliary force head.
        # Keep the limitation explicit rather than reporting fake wrench errors.
        settings['wrench_evaluation'] = 'not_supported_by_act_policy_adapter'
    return {'dataset': dict(dataset), 'evaluation': settings}
