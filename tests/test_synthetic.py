"""The synthetic files must be readable by the real dataloaders, and the full
training loop must run on them. This is the only test that exercises
`train_one` end to end, since the real datasets cannot ship with the
repository.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest

from neurostate.config import load_config
from neurostate.data import (
    create_chbmit_dataloaders,
    create_sleep_edf_dataloaders,
)
from neurostate.synthetic import (
    SYNTHETIC_PROFILE,
    make_synthetic_dataset,
    write_chbmit,
    write_sleep_edf,
)
from neurostate.train import train_one

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def test_sleep_edf_schema(tmp_path):
    path = write_sleep_edf(tmp_path / 's.h5', n_ids=10, epochs_per_id=12,
                           n_samples=600)
    with h5py.File(path, 'r') as f:
        assert set(f.keys()) == {'epochs', 'labels', 'subject_ids'}
        assert f['epochs'].shape == (120, 3, 600)
        assert f['epochs'].dtype == np.float32
        assert set(np.unique(f['labels'][:])) <= set(range(5))
        assert isinstance(f['subject_ids'][0], bytes)
    train, val, test = create_sleep_edf_dataloaders(path, n_samples=600,
                                                    verbose=False)
    batch = next(iter(test))
    assert batch['epoch'].shape[1:] == (3, 3, 600)


def test_chbmit_split_has_seizures_everywhere(tmp_path):
    path = write_chbmit(tmp_path / 'c.h5', n_samples=600)
    loaders = create_chbmit_dataloaders(path, verbose=False)
    for ld in loaders:
        labels = [w['label'] for w in ld.dataset.windows]
        assert 0 < sum(labels) < len(labels)


def test_tuab_is_rejected(tmp_path):
    cfg = load_config(CONFIGS / 'tuab.yaml')
    with pytest.raises(ValueError, match='TUAB'):
        make_synthetic_dataset(cfg, tmp_path)


def test_train_one_runs_every_phase(tmp_path):
    cfg = load_config(CONFIGS / 'sleep_edf.yaml', SYNTHETIC_PROFILE)
    path = write_sleep_edf(tmp_path / 's.h5', n_ids=10, epochs_per_id=12,
                           n_samples=cfg['n_samples'])
    cfg['h5_path'] = str(path)
    results, trace = train_one(cfg, seed=0, device='cpu',
                               ckpt_dir=tmp_path / 'ckpt')
    assert [t['phase'] for t in trace] == [
        'warmup', 'formation', 'formation', 'full']
    assert 0.0 <= results['accuracy'] <= 1.0
    assert 'boundary_std' in results
    assert (tmp_path / 'ckpt' / 'sleep_edf_seed0.pt').exists()
