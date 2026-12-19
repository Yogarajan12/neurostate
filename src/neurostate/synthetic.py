"""Synthetic HDF5 files with the schema of the preprocessed datasets.

All three datasets used in the paper require registration or a data use
agreement, so none can ship with the repository. These generators write small
files that the real dataloaders read without modification, which lets the
full training pipeline (data loading, splitting, the three-phase curriculum,
checkpoint selection, evaluation) run end to end on a CPU in under a minute.

The files use the same dataset names, dtypes and identifier formats as the
real ones. Epoch length is a parameter: `SYNTHETIC_PROFILE` uses 6-second
epochs and a narrower, shallower model, because the published configuration
takes roughly nine seconds per batch on a laptop CPU. The architecture and
code path are the same; only the sizes differ.

The signals are sinusoids at a class-dependent frequency plus Gaussian noise,
with labels laid out in runs so that windows contain genuine label
transitions. They exist to exercise the code path, not to say anything about
EEG. Numbers produced from them carry no scientific meaning.

TUAB is not covered. Its split is over epochs rather than recordings and a
window needs three consecutive surviving indices, so only about 4 per cent of
test epochs start a window (604 windows from roughly 14,900 test epochs in
the published run). A synthetic file large enough to leave a usable test set
would defeat the point of a quick run.
"""

from pathlib import Path

import h5py
import numpy as np

__all__ = ["SYNTHETIC_LOADERS", "SYNTHETIC_PROFILE", "write_sleep_edf",
           "write_chbmit", "make_synthetic_dataset"]

SAMPLE_RATE = 100.0
N_SAMPLES = 3000

# Overrides applied on top of a dataset config for a synthetic run: a
# four-epoch curriculum that visits warmup, formation and full once each, and
# a small model so that the run finishes on a CPU.
SYNTHETIC_PROFILE = {
    'n_epochs': 4, 'warmup_epochs': 1, 'formation_epochs': 2, 'patience': 1,
    'n_samples': 600, 'embed_dim': 32, 'n_layers': 2, 'n_intra': 2,
    'n_inter': 1, 'n_cross': 1, 'cp_hidden': 16,
}

# One dominant frequency per class, loosely echoing the band that
# characterises it. Only the ordering matters for the synthetic task.
_SLEEP_FREQS = (10.0, 6.0, 13.0, 2.0, 8.0)   # Wake, N1, N2, N3, REM
_CHB_FREQS = (8.0, 20.0)                     # normal, seizure


def _signal(rng, freq, n_channels, n_samples=N_SAMPLES, noise=1.0):
    t = np.arange(n_samples) / SAMPLE_RATE
    phase = rng.uniform(0, 2 * np.pi, size=(n_channels, 1))
    x = np.sin(2 * np.pi * freq * t[None, :] + phase)
    x += noise * rng.standard_normal((n_channels, n_samples))
    x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    return x.astype(np.float32)


def _runs(rng, n_epochs, n_classes, min_run=1, max_run=4):
    labels = []
    current = int(rng.integers(n_classes))
    while len(labels) < n_epochs:
        labels.extend([current] * int(rng.integers(min_run, max_run + 1)))
        current = (current + int(rng.integers(1, n_classes))) % n_classes
    return np.array(labels[:n_epochs], dtype=np.int64)


def write_sleep_edf(path, n_ids=20, epochs_per_id=30, n_channels=3,
                    n_samples=N_SAMPLES, seed=0):
    """Write a file readable by `create_sleep_edf_dataloaders`.

    Identifiers follow the Sleep-EDF PSG naming pattern so that any code
    inspecting them sees the same string format as the real file.
    """
    rng = np.random.default_rng(seed)
    n = n_ids * epochs_per_id
    epochs = np.empty((n, n_channels, n_samples), dtype=np.float32)
    labels = np.empty(n, dtype=np.int64)
    ids = []
    for k in range(n_ids):
        lab = _runs(rng, epochs_per_id, len(_SLEEP_FREQS))
        for j, y in enumerate(lab):
            i = k * epochs_per_id + j
            epochs[i] = _signal(rng, _SLEEP_FREQS[y], n_channels, n_samples)
            labels[i] = y
        ids.extend([f'SC4{k:03d}E0'.encode()] * epochs_per_id)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('epochs', data=epochs)
        f.create_dataset('labels', data=labels)
        f.create_dataset('subject_ids', data=np.array(ids, dtype='S16'))
        f.attrs['synthetic'] = True
    return path


def write_chbmit(path, n_subjects=8, epochs_per_subject=40, n_channels=17,
                 n_samples=N_SAMPLES, seed=0):
    """Write a file readable by `create_chbmit_dataloaders`.

    Each subject gets a distinct number of seizure epochs so that the
    deterministic round-robin split in `round_robin_split` has a well-defined
    order, and every split receives at least one seizure run.
    """
    rng = np.random.default_rng(seed)
    n = n_subjects * epochs_per_subject
    epochs = np.empty((n, n_channels, n_samples), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    ids = []
    for k in range(n_subjects):
        lab = np.zeros(epochs_per_subject, dtype=np.int64)
        run = 3 + (n_subjects - k) % 5
        start = int(rng.integers(5, epochs_per_subject - run - 5))
        lab[start:start + run] = 1
        for j, y in enumerate(lab):
            i = k * epochs_per_subject + j
            epochs[i] = _signal(rng, _CHB_FREQS[y], n_channels, n_samples)
            labels[i] = y
        ids.extend([f'chb{k + 1:02d}'.encode()] * epochs_per_subject)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('epochs', data=epochs)
        f.create_dataset('labels', data=labels)
        f.create_dataset('subject_ids', data=np.array(ids, dtype='S8'))
        f.attrs['synthetic'] = True
    return path


SYNTHETIC_LOADERS = {
    'sleep_edf': ('sleep_edf_synthetic.h5', write_sleep_edf),
    'chbmit': ('chbmit_synthetic.h5', write_chbmit),
}


def make_synthetic_dataset(cfg, data_dir, seed=0):
    """Write the synthetic file for a config's loader and point it there.

    Returns a copy of the config with `h5_path` replaced. Raises for TUAB;
    see the module docstring.
    """
    loader = cfg.get('loader', 'sleep_edf')
    if loader not in SYNTHETIC_LOADERS:
        raise ValueError(
            f"no synthetic generator for loader '{loader}'. TUAB's "
            "epoch-level split leaves too few test windows for a quick run; "
            "use configs/sleep_edf.yaml or configs/chb_mit.yaml.")
    fname, writer = SYNTHETIC_LOADERS[loader]
    path = Path(data_dir) / fname
    writer(path, n_channels=cfg['n_channels'],
           n_samples=cfg.get('n_samples', N_SAMPLES), seed=seed)
    out = dict(cfg)
    out['h5_path'] = str(path)
    return out
