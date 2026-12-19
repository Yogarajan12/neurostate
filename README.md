# NeuroState: Gradient-Isolated Boundary Learning for Interpretable EEG Transformers

[![Paper](https://img.shields.io/badge/IEEE%20Xplore-10.1109%2FMLSP68619.2026.11772615-00629B.svg)](https://doi.org/10.1109/MLSP68619.2026.11772615)
[![Venue](https://img.shields.io/badge/IEEE%20MLSP-2026-blue.svg)](https://doi.org/10.1109/MLSP68619.2026.11772615)
[![Tests](https://github.com/Yogarajan12/neurostate/actions/workflows/ci.yml/badge.svg)](https://github.com/Yogarajan12/neurostate/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Yogarajan Sivakumar, Hong Man · Department of Electrical and Computer
Engineering, Stevens Institute of Technology

**Paper:** [accepted version (PDF)](paper/NeuroState_MLSP2026_accepted.pdf) ·
[published version (IEEE Xplore)](https://doi.org/10.1109/MLSP68619.2026.11772615) ·
**Poster:** [PDF](poster/neurostate_ieeemlsp_poster.pdf) ·
**Contact:** yogarajan1@outlook.sg

> **TL;DR.** An auxiliary output trained alongside a classifier can silently
> settle to a constant while the main task looks healthy. In an EEG
> transformer whose boundary head shapes attention, ten of eleven controlled
> interventions ended in this *auxiliary head collapse*. The one that did
> not is **gradient isolation**: a three-phase curriculum that blocks the
> classification gradient from reaching the boundary head while it forms.
> Over five seeds: Cohen's κ 0.596 ± 0.018 on Sleep-EDF staging and AUROC
> 0.924 ± 0.014 on CHB-MIT cross-subject seizure detection. The analyses
> that came back negative are reported here too, and they limit what the
> learned boundaries can be said to mean.

<p align="center">
  <img src="assets/architecture.png"
       alt="NeuroState architecture: multi-resolution encoder feeding a boundary module whose output is stop-gradiented into four layers of regime-structured attention, then centre-epoch pooling and an MLP classifier"
       width="900">
</p>

**Figure 1 of the paper.** The circled stop-gradient symbol between the fusion MLP
and the regime mask is the intervention: during formation the classification
gradient cannot cross it, while the ACBL losses still reach the boundary
module from below.

---

## Results

Five training seeds, fixed data split, mean ± sample standard deviation. Every
value is regenerated from `results/` by `scripts/make_tables.py`, not
typed in by hand.

| Dataset | Acc | AUROC | κ | Sens. | Bnd Std |
|---|---|---|---|---|---|
| Sleep-EDF (5-class staging) | 0.698 ± 0.013 | n/a | 0.596 ± 0.018 | n/a | 0.026 ± 0.003 |
| CHB-MIT (cross-subject seizure) | 0.901 ± 0.043 | 0.924 ± 0.014 | 0.356 ± 0.132 | 0.796 ± 0.047 | 0.014 ± 0.006 |
| TUAB (abnormality)<sup>†</sup> | 0.916 | 0.913 | 0.545 | 0.569 | 0.003 |

How to read the columns: **Acc** is accuracy. **AUROC** measures how well the
model ranks seizure windows above normal ones (1.0 is perfect, 0.5 is chance).
**κ** (Cohen's kappa) is agreement corrected for chance; on CHB-MIT it is low
next to the AUROC because only 3.5 per cent of test windows are seizures,
which pulls kappa down even when ranking is strong. **Sens.** is the share of
true seizure windows caught. **Bnd Std** is the standard deviation of the
boundary output: near zero means the head has gone flat.

<sup>†</sup> Single seed. Unlike the other rows, its boundary figure is a mean
per-window standard deviation, as the paper's Table 2 footnote states. The
shipped result file records that statistic per class (0.0023 abnormal, 0.0027
normal), so this one cell is not regenerated from `results/` and is excluded
from the provenance check. TUAB is a **specificity control**, not a
performance result: its labels apply to whole recordings, so no window
contains a transition, and a flat boundary output is the expected response.
The TUAB run also differs from the others in its training recipe (no variance
penalty) and its split (over epochs, not recordings). Read
[`docs/reproducibility.md`](docs/reproducibility.md) before quoting it.

**On the Sleep-EDF accuracy.** It sits well below published sleep stagers
(AttnSleep 0.829, L-SeqSleepNet 0.886), and several things separate the
numbers. The largest is the data: preprocessing kept only annotations lasting
exactly one 30-second epoch, which leaves a subset dominated by short,
transitional runs, the hardest epochs to classify, whereas published results
use full recordings dominated by stable sleep. Context length explains part
of the remaining gap to long-context models such as L-SeqSleepNet (200 epochs
of context, with SHHS pretraining), but not the gap to AttnSleep, which uses
the same 3-epoch context. The split is also over recordings rather than
people, which if anything favours these numbers. The comparison is published
numbers alongside the differences that bear on them, not a matched benchmark.

**Collapse (Table 1, single seed, Sleep-EDF).** The 0.020 line labels a
degenerate boundary distribution. It is a descriptive cutoff calibrated
against the shuffled-input null, not a statistical test. The two alternative
parameterisations produce no comparable boundary statistic, so their
degeneracy rests on accuracy and on inspection of the learned outputs. The
ACBL rows are cumulative, not alternatives.

| Category | Intervention | Acc | Bnd Std |
|---|---|---|---|
| Masking | Sigmoid mask | 0.703 | 0.010 |
| | Gumbel-Softmax | 0.642 | 0.003 |
| | Hard threshold | 0.677 | 0.004 |
| ACBL loss | Boundary losses alone | 0.667 | 0.011 |
| | + variance penalty | 0.690 | 0.007 |
| | **+ gradient isolation** | **0.718** | **0.028** |
| Scheduling | Bimodal + extended formation | 0.626 | 0.014 |
| | Temperature anneal + focal | 0.666 | 0.006 |
| Architectural | Cumulative product masking | 0.678 | 0.018 |
| Alt. parameterisation | Differentiable HMM | 0.546 | n/a |
| | Query-based segmentation | 0.707 | n/a |

Full write-up of what each intervention tried and how it failed:
[`docs/collapse_experiments.md`](docs/collapse_experiments.md).

---

## Quickstart

```bash
git clone https://github.com/Yogarajan12/neurostate.git
cd neurostate
pip install -e ".[dev]"           # add ".[preprocessing]" for MNE and ruptures

pytest -q                         # 19 tests, CPU, a few seconds
python scripts/make_tables.py --check   # regenerate Table 2 from results/
python demo/collapse_demo.py      # the useful-when-flat property, ~10 s

# The real training pipeline end to end, no dataset access needed
python scripts/train.py --config configs/sleep_edf.yaml --synthetic --seeds 42
python scripts/train.py --config configs/chb_mit.yaml   --synthetic --seeds 42
```

All three datasets need registration or a data use agreement, so none ship
here. `--synthetic` writes a small file with the same HDF5 schema as the
preprocessed data and runs it through the real loaders, splitting, all three
curriculum phases, checkpoint selection and evaluation, in about 20 seconds
per seed on a laptop CPU. To fit that budget it shortens the curriculum to
four epochs and shrinks the model (6-second epochs, width 32, two layers;
see `neurostate.synthetic.SYNTHETIC_PROFILE`). Its output checks that the
pipeline runs. It says nothing about EEG, and its boundary statistics are
not comparable with the paper's. CI runs every command above on Python 3.10
and 3.13.

---

## How it works

Brain recordings (EEG) move through states: awake, light sleep, deep sleep, a
seizure, back to normal. Modern AI models are good at naming the state. They
are not built to say *when* the state changed, and in the clinic the timing
often matters as much as the label.

The natural fix is to give the model a second, small output that marks the
moments of change, and to let that output steer how the model reads the
signal. This project tried exactly that, and found something more useful than
the fix itself: **the second output quietly stops working.** It settles into a
flat, near-constant signal that says nothing, while the model's main accuracy
looks perfectly healthy. Nothing in the usual training curves warns you.

We call this **auxiliary head collapse**. Across eleven controlled attempts to
prevent it, only one worked: changing the *order* in which the two learning
signals are allowed to reach the boundary output, a technique we call
**gradient isolation**. The paper shows why the collapse happens, shows that
it survives every other fix we tried, and is careful about how much the
resulting boundaries can be trusted to mean.

### EEG and brain states

EEG measures tiny electrical signals from the scalp. Clinicians cut a
recording into 30-second chunks called **epochs** and label each one. In sleep
studies the labels are sleep stages (Wake, N1, N2, N3, REM). In epilepsy
monitoring the label is seizure or normal. The places where the label changes
are **transitions** or **boundaries**.

Transitions carry clinical meaning. How fast a seizure starts can guide
treatment. How often and how abruptly someone moves between sleep stages helps
diagnose disorders such as narcolepsy and sleep apnoea. A model that labels
each epoch correctly but cannot point to the moment of change is giving half
the picture.

### Transformers and attention

A **transformer** is a neural network that reads a sequence by letting every
position "look at" every other position and decide which ones matter. That
looking step is called **attention**. Most EEG transformers apply attention
the same way everywhere: a moment in the middle of deep sleep is treated much
like a moment right at the edge of waking up.

### The NeuroState design

NeuroState adds a small **boundary head**: a module that outputs, for every
time step, a probability that a change is happening there. Those
probabilities then shape attention:

```
C_i = Σ_{j≤i} b(j)          S_ij = exp(−|C_i − C_j|)
```

In words: add up the boundary probabilities as you move through time (`C`).
Two moments with little boundary mass between them are probably in the same
state, so `S` is close to 1 and they attend to each other strongly. Two
moments separated by a likely boundary get a small `S`, so they attend to each
other less. Some attention heads are told to look *within* a state, some
*across* states, and some ignore the boundaries entirely.

The hope was that the model would learn where the boundaries are because
knowing them helps it classify.

### What actually happened: the head goes flat

It did not. The boundary output drifted towards a constant value, the same
number at every time step, and stayed there.

The reason is a property we call **useful-when-flat**. If `b(t)` is constant,
`C` just grows in a straight line with time, and `S` becomes a simple rule:
"pay more attention to nearby moments, less to distant ones." That simple
rule is already a good way to read EEG. It supports above-0.70 accuracy on
Sleep-EDF by itself.

So the classifier is happy with a flat boundary output. It has no reason to
push the boundary head to become informative, and in practice its learning
signal pulls the head towards flatness. An everyday comparison: a student
sitting next to someone who always has the right answer never needs to learn
the material. Grading the student harder does not help while they can still
see their neighbour's paper.

### The fix: separate the learning signals for a while

In training, every part of a network is adjusted by **gradients**: signals
that say "move this way to reduce the error". The boundary head receives
gradients from two places: its own targets (where boundaries should be) and
the classifier (whatever makes classification easier). The second source is
the one that flattens it.

**Gradient isolation** blocks the classifier's gradient from reaching the
boundary head during a middle "formation" phase of training, while the
boundary head's own targets keep teaching it:

```python
b = boundary_head(h)
b_attn = isolate(b, active=schedule.detach_boundaries(epoch))  # stop-grad
logits = classifier(h, b_attn)
loss = cross_entropy(logits, y) + lam * acbl(b, ...)           # b, not b_attn
```

Training runs in three phases:

1. **Warmup** (epochs 0 to 2): classification only, so the network first learns
   useful features.
2. **Formation** (epochs 3 to 14): the boundary head learns from its own
   targets, and the classifier cannot interfere.
3. **Full** (epoch 15 onwards): everything is connected again. By now the
   attention depends on real boundary structure, so flattening the head would
   cost accuracy, and the structure survives.

The block has to be one-way. Block both directions and the boundary head can
no longer learn from the network at all. Block neither and the collapse
returns. **The asymmetry is the mechanism.**

The boundary head's own targets come from a bundle of losses called
**Attention-Contrastive Boundary Learning (ACBL)**: pseudo-targets from how
much the network's internal features change over time, Gaussian bumps placed
at known label transitions, a prior that encourages attention to stay within
a sleep stage, and a penalty on flat outputs.

See the mechanism on a laptop, with no dataset access:

```bash
pip install -e .
python demo/collapse_demo.py
```

The demo is a small synthetic version of the setup. It reproduces the *cause*
of collapse, not the collapse itself: a deliberately flat boundary output
classifies almost as well as a learned one (0.825 against 0.831 in the
reference run), which is why the classifier gives the head no reason to learn. At this small scale,
with a strong variance penalty, the jointly trained head does not actually go
flat; the collapse reported in the paper appears in the full setting on real
EEG. Read the demo as an illustration of the cause, and Table 1 below as the
evidence.

<p align="center">
  <img src="assets/boundary_trajectories.png"
       alt="Boundary standard deviation per epoch across five seeds, rising above the degeneracy threshold once the isolated formation phase begins"
       width="720">
</p>

Boundary structure is absent during warmup, forms once ACBL switches on under
isolation, and settles above both the shuffled-input null and the 0.020
degeneracy line. Regenerate with `python scripts/make_figures.py`.

---

## What the evidence supports, and what it does not

This section states where each claim sits, so that a reader does not have to
reconstruct it from the tables.

### Supported

**Auxiliary head collapse is a real and robust failure mode.** Eleven
interventions in five categories, consistent degeneracy. Making the mask
discrete does not change the dynamics. Aggressive scheduling finds new
degenerate solutions rather than escaping them. Cumulative-product masking
collapses to all-ones instead of all-zeros, so the masking operation sets the
*direction* of the collapse while the pathology itself stays the same.

**Gradient isolation is the only intervention among the eleven that produces
a non-degenerate boundary head.** The variance penalty is necessary but not
sufficient (0.007 without isolation): penalising flatness does not by itself
tell the head where one boundary should be rather than another.

**Gaussian targets are what the head cannot do without.** Of the four ACBL
ablations, removing the label-derived Gaussian targets causes complete
collapse on both datasets. Gradient isolation protects the boundary head while
it learns, but something must tell it what to learn. Isolation itself matters
most on 5-class Sleep-EDF (0.028 to 0.005) and least on binary seizure
detection (0.035 to 0.030), where the stronger signal lets the ACBL losses
compete with classification gradients even without detachment.

**The result is not knife-edge in the schedule.** Sweeping (warmup,
formation) over (3,12), (1,12) and (3,16) gives accuracy 0.690 to 0.711 and
boundary std 0.019 to 0.033, all above the null. Phase lengths and loss
weights were fixed in advance and never selected on test data; they were
reused across all three datasets, except that the TUAB run omitted the
variance penalty.

**On Sleep-EDF the learned boundary distribution exceeds a shuffled-input
null in every seed**, by 1.47x to 1.94x (null 0.0154, observed
0.026 ± 0.003). The null is measured for one model on one dataset and is not
transferred elsewhere.

### Preliminary

**Concept-based and spectral analyses.** TCAV (a method that tests whether a
human-defined concept, such as "alpha-band power", pushes the model towards a
given prediction) gives scores that align with clinical expectation: alpha
drives Wake at 0.81, the spindle band drives N1 at 0.75. Boundary-conditioned
spectral contrasts are large and significant. These are consistent with the
boundaries carrying neurophysiological meaning, but they do not establish it,
and the paper presents them as preliminary. The reported pairs are also the
strongest of a mixed set: the delta concept does not positively influence N3,
the pair clinical expectation would predict most confidently. See
[`docs/results.md`](docs/results.md).

### Named non-results

These are reported in the paper and reproduced by
`scripts/analyse_boundaries.py`. They are the reason the interpretability
claims are scoped as they are.

**The CHB-MIT conditional analysis is null.** If the head marked transitions,
windows containing one would show more boundary variation than windows
without. Across five seeds they are indistinguishable: Mann-Whitney
p ≥ 0.21, Cohen's d = −0.25 ± 0.20. Only 59 of 1,496 test windows contain a
transition.

**The centre-versus-surround effect is window geometry, not seizure
content.** Mean centre activation exceeds the flanking epochs in 98.9 ± 1.7%
of seizure windows, but also in 99.9 ± 0.2% of the 1,443 non-seizure windows,
and the margin is *larger* in the latter (d = −0.82 ± 0.27). The centre epoch
is bracketed by two epoch joins while each flanking epoch borders only one.
Run on seizure windows alone, this analysis looks like a seizure effect;
running both classes is what shows otherwise.

**On Sleep-EDF the head tracks junction position more than signal content.**
Boundary std is 0.0221 on windows contiguous in recording time against 0.0226
on windows containing a splice. If the head responded to physiological change
rather than window position, these would differ. They do not. This is the
strongest single constraint on the interpretability claims.

**Sub-epoch onset localisation is not established.** Across the 53
seizure-centred test windows, the nearest boundary peak sits a median 30.0 s
(mean 21.5 s) from the annotated onset. A PELT baseline reaches a median of
10.5 s, but it produced a changepoint in only three of those windows, so the
comparison is weak in both directions. Neither figure is a detection latency.
The 0.46 s figure is a supervised alignment offset on n = 7, not a detection
latency either.

<p align="center">
  <img src="assets/scope_analyses.png"
       alt="Three panels showing no difference between transition and non-transition windows, contiguous and spliced windows, and seizure and non-seizure windows"
       width="880">
</p>

### Scope

The collapse and gradient-isolation findings are established **within the EEG
settings measured here**. That collapse appears across four very different
ways of representing boundaries suggests the cause lies in the joint
optimisation itself. Gradient isolation, however, was tested only on the
sigmoid parameterisation, and has not been applied to the other three or
outside EEG. The `isolate` utility is offered because the mechanism is
general in principle, not because generality has been shown.

---

## A practical checklist for auxiliary heads

If you add an auxiliary output to a model, whether for boundaries,
uncertainty, attention routing or explanation, these checks come straight
from what this project needed:

1. **Measure the auxiliary output directly.** Track a statistic of it (here,
   its standard deviation) during training, not just the total loss.
2. **Build a null.** Run the trained model on input with the structure
   destroyed (here, temporally shuffled windows) and see what the statistic
   looks like when there is nothing to find.
3. **Check whether the flat version is already good enough.** Replace the
   auxiliary output with a constant and measure the main task. If accuracy
   barely moves, the main task gives the auxiliary head no reason to learn.
4. **Use controls that could fail.** Compare windows with and without the
   thing the head is meant to detect, and compare positive and negative
   classes, before reading meaning into its output.
5. **Check what the targets anchor to.** If the auxiliary targets are placed
   at fixed positions, the head may learn the positions rather than the
   signal.

---

## Reproducing the paper

```bash
# Reproduce a published table row
python scripts/train.py --config configs/sleep_edf.yaml --seeds 42 43 44 45 46

# Reproduce a collapse-table row
python scripts/train.py --config configs/variants/no_isolation.yaml --seeds 42

# Boundary analyses, including the non-results above
python scripts/analyse_boundaries.py \
    --config configs/chb_mit.yaml \
    --checkpoint results/runs/checkpoints/chb_mit_seed42.pt

# Regenerate the paper tables from stored results and check them
python scripts/make_tables.py --check
```

Data preparation is documented in [`docs/data.md`](docs/data.md). All three
datasets require registration or a data use agreement, and none are
redistributed here.

| Workload | Hardware | Time |
|---|---|---|
| Tests, demo, table regeneration | CPU | seconds |
| Synthetic end-to-end run | CPU | about 20 s per seed |
| Sleep-EDF training | NVIDIA L4, T4 or A100 | about 2.8 GPU-hours per seed |
| CHB-MIT training | NVIDIA L4, T4 or A100 | about 1 GPU-hour per seed |
| Table 2, Sleep-EDF and CHB-MIT rows (10 runs) | as above | about 19 GPU-hours |

Data preparation is documented in [`docs/data.md`](docs/data.md). The
published runs did not enforce deterministic kernels, so a reproduction
should land within the run-to-run band documented in
[`docs/reproducibility.md`](docs/reproducibility.md) rather than on the exact
figure.

### Datasets

| Dataset | Task | What was used | Access |
|---|---|---|---|
| Sleep-EDF Expanded | 5-class sleep staging | 147 recordings (at most 78 people), 3 channels, 7,360 epochs | PhysioNet |
| CHB-MIT | Seizure vs normal | 12 subjects, 17 channels, 9,639 epochs | PhysioNet |
| TUAB | Normal vs abnormal EEG | 19 channels, 74,395 epochs | Temple University data agreement |

Three properties of the data matter for reading the results, and all three
are documented in full in [`docs/reproducibility.md`](docs/reproducibility.md):
the Sleep-EDF split is over recordings, so one person's two nights can sit on
opposite sides of it; CHB-MIT combines two preprocessing pipelines, one of
which used overlapping windows around seizures for three subjects, including
test subject chb05; and the TUAB split is over epochs rather than recordings.

---

## Paper-to-code map

| Paper | What it is | Code |
|---|---|---|
| Sec. 3.1, Eq. (1) | Per-scale cosine contrast `d_s(t)` | `src/neurostate/model.py :: ContrastiveBoundaryModule._compute_contrast` |
| Sec. 3.1, Eq. (2) | Fusion MLP giving `b(t)`, plus the consistency term | `src/neurostate/model.py :: ContrastiveBoundaryModule.forward` |
| Sec. 3.1, Eq. (3) | Same-regime mask `S_ij` and the three head groups | `src/neurostate/model.py :: RegimeStructuredAttention` |
| Sec. 3.2 | Warmup, formation and full phases; the directional stop-gradient | `src/neurostate/isolation.py :: PhaseSchedule, isolate` |
| Sec. 3.2, Eq. (4) | `L_pseudo` | `src/neurostate/losses.py :: PseudoBoundaryLoss` |
| Sec. 3.2, Eq. (4) | `L_Gauss` and `L_KL` | `src/neurostate/losses.py :: AttentionPriorLoss` |
| Sec. 3.2, Eq. (4) | `L_var` and the weighted `L_ACBL` | `src/neurostate/losses.py :: ACBLLoss` |
| Sec. 3.2, Eq. (5) | Phase-dependent total objective, checkpoint selection | `src/neurostate/train.py :: train_one` |
| Sec. 4.1 | Splits for each dataset | `src/neurostate/data.py :: create_sleep_edf_dataloaders, round_robin_split, create_tuab_dataloaders` |
| Table 1 | Collapse sweep | `configs/variants/` (config-expressible rows), [`docs/collapse_experiments.md`](docs/collapse_experiments.md) (all eleven) |
| Table 2 | Cross-task results | `results/*_results.json`, `scripts/make_tables.py` |
| Table 3 | ACBL ablations | `configs/variants/no_*.yaml` |
| Sec. 4.2 | Shuffled-input null | `src/neurostate/analysis.py :: null_boundary_std` |
| Sec. 4.3 | Conditional, centre-versus-surround and contiguity tests | `src/neurostate/analysis.py`, `scripts/analyse_boundaries.py` |

Where the code and the paper differ in a detail (for example, the
consistency term averages over scales where the paper sums), the difference
is recorded in [`docs/method.md`](docs/method.md).

---

## Using gradient isolation elsewhere

```python
from neurostate.isolation import PhaseSchedule, isolate

schedule = PhaseSchedule(warmup_epochs=3, formation_epochs=12)

aux = auxiliary_head(h)
aux_in = isolate(aux, active=schedule.detach_boundaries(epoch))
logits = primary_pathway(h, aux_in)
loss = criterion(logits, y)
if schedule.use_auxiliary_loss(epoch):
    loss = loss + lam * auxiliary_objective(aux)   # undetached
```

`isolate` passes the auxiliary output forward unchanged but stops the primary
loss from sending gradients back through it while `active` is true. The
auxiliary objective uses the original, undetached output, so the head keeps
learning from its own targets.

---

## Limitations and next steps

In rough order of value:

1. **Re-preprocess Sleep-EDF keeping continuous runs**, then re-run the
   contiguity analysis. This directly tests whether the boundaries track
   physiology once the joins are gone.
2. **Supervise the boundary head independently** of the labels used to
   validate it, so that the interpretability tests are not partly circular.
3. **Split Sleep-EDF by person** and **TUAB by recording**, removing the two
   kinds of overlap between training and test data.
4. **Rebuild CHB-MIT through a single pipeline.**
5. **Run the collapse table across several seeds.**
6. **Add matched-protocol baselines** on the same splits.
7. **Apply gradient isolation to auxiliary heads outside EEG**, to test how
   far the optimisation result reaches.

---

## Repository layout

```
src/neurostate/      model, ACBL losses, isolation, data, training, analyses,
                     synthetic data generator
configs/             one YAML per dataset; variants/ reproduce table rows
scripts/             train, analyse boundaries, regenerate tables and figures
results/             result files behind every published number
demo/                synthetic CPU demo of the useful-when-flat property
docs/                method, collapse experiments, data, results,
                     reproducibility, wider context
notebooks/           the notebooks that produced the published runs
tests/               mechanism, model, table-provenance and end-to-end tests
assets/              figures used in this README
paper/, poster/      accepted manuscript and IEEE MLSP 2026 poster
```

Module and parameter names match the notebooks that produced the published
results, so checkpoints from those runs load without remapping keys.

## Documentation

- [`docs/method.md`](docs/method.md): architecture and ACBL as implemented,
  including per-dataset training recipes
- [`docs/collapse_experiments.md`](docs/collapse_experiments.md): all eleven
  interventions, what each tried, how each failed
- [`docs/data.md`](docs/data.md): obtaining and preprocessing each dataset
- [`docs/results.md`](docs/results.md): every number and the file it comes
  from
- [`docs/reproducibility.md`](docs/reproducibility.md): split behaviour,
  known limitations, what to check before comparing against published work
- [`docs/context.md`](docs/context.md): why the findings matter beyond EEG
  (optimisation, attention, interpretability, medical AI), and a glossary
- [`MODEL_CARD.md`](MODEL_CARD.md): intended use, evaluation, limitations
- [`CONTRIBUTING.md`](CONTRIBUTING.md): conventions, what not to change, and
  behaviour that looks like a bug but is deliberate

## Citation

```bibtex
@inproceedings{sivakumar2026neurostate,
  title     = {NeuroState: Gradient-Isolated Boundary Learning for
               Interpretable {EEG} Transformers},
  author    = {Sivakumar, Yogarajan and Man, Hong},
  booktitle = {2026 IEEE 36th International Workshop on Machine Learning
               for Signal Processing (MLSP)},
  pages     = {1--6},
  year      = {2026},
  address   = {Atlanta, GA, USA},
  doi       = {10.1109/MLSP68619.2026.11772615},
}
```

## Licence

Code released under the MIT Licence. The datasets carry their own terms and
are not redistributed here; see [`docs/data.md`](docs/data.md).

The accepted manuscript in `paper/` is posted under IEEE's author posting
policy:

> © 2026 IEEE. Personal use of this material is permitted. Permission from
> IEEE must be obtained for all other uses, in any current or future media,
> including reprinting/republishing this material for advertising or
> promotional purposes, creating new collective works, for resale or
> redistribution to servers or lists, or reuse of any copyrighted component
> of this work in other works. The accepted version is posted here under
> IEEE's author posting policy; the published version is on IEEE Xplore.

This is research code. It is not a medical device and must not be used for
clinical decision-making.
