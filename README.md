# NeuroState

**Gradient-Isolated Boundary Learning for Interpretable EEG Transformers**

Yogarajan Sivakumar, Hong Man · Department of Electrical and Computer
Engineering, Stevens Institute of Technology

Published in the **2026 IEEE International Workshop on Machine Learning for
Signal Processing (MLSP)**, Atlanta, 28 September to 1 October 2026.

**Paper:** [accepted version (PDF)](paper/NeuroState_MLSP2026_accepted.pdf) ·
[published version (IEEE Xplore)](https://doi.org/10.1109/MLSP68619.2026.11772615) ·
DOI [10.1109/MLSP68619.2026.11772615](https://doi.org/10.1109/MLSP68619.2026.11772615)<br>
**Poster:** [PDF](poster/neurostate_ieeemlsp_poster.pdf)<br>
**Contact:** yogarajan1@outlook.sg

> © 2026 IEEE. Personal use of this material is permitted. Permission from
> IEEE must be obtained for all other uses, in any current or future media,
> including reprinting/republishing this material for advertising or
> promotional purposes, creating new collective works, for resale or
> redistribution to servers or lists, or reuse of any copyrighted component
> of this work in other works. The accepted version is posted here under
> IEEE's author posting policy; the published version is on IEEE Xplore.

---

## The short version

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

---

## The idea, from the ground up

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

<p align="center">
  <img src="assets/architecture.png"
       alt="NeuroState architecture: multi-resolution encoder feeding a boundary module whose output is stop-gradiented into four layers of regime-structured attention, then centre-epoch pooling and an MLP classifier"
       width="900">
</p>

Figure 1 of the paper. The circled stop-gradient symbol between the fusion MLP
and the regime mask is the intervention: during formation the classification
gradient cannot cross it, while the ACBL losses still reach the boundary
module from below.

---

## Why this matters beyond this paper

The paper's claims are scoped to the EEG settings it measured. The points
below explain why the questions it raises are relevant more widely. Where a
connection to other work is drawn, it is a connection worth testing, not a
result this paper has shown.

### Brain signal processing and EEG

Most EEG deep learning treats each 30-second epoch as a separate
classification problem. Sleep medicine and epilepsy care, however, are
partly about *dynamics*: how often states change, how abruptly, and in what
order. Classical changepoint methods such as PELT find changes well but sit
outside the model as a separate preprocessing step. NeuroState is an attempt
to put changepoint detection inside the model and let it shape how the model
reads the signal. The finding that this does not happen by default, and the
recipe that makes it happen, are directly useful to anyone building
transition-aware EEG models.

The project is also a case study in how dataset construction shapes what a
model can learn. On Sleep-EDF the preprocessing kept only short, one-epoch
annotations and joined epochs that were far apart in time. The analyses here
show that the boundary head responds to those joins as much as to real
physiological change. Anyone building windows from EEG epochs should check
how many windows are actually continuous in time.

### Transformers and attention

Attention masks are a common way to give transformers structure: which tokens
may look at which. This work shows a trap in learned masks. If the mask
degrades into something that is still a reasonable default (here, a simple
distance decay), the network has no reason to make it more informative. The
same question applies to any model where a learned module produces a mask,
bias or routing signal for attention: is the learned version doing better
than its own flat fallback?

### Machine learning optimisation and multi-task learning

Adding an auxiliary task with its own loss is standard practice. It is often
assumed that if the auxiliary loss is in the objective, the auxiliary output
is learning something. This paper is evidence that the assumption can fail
silently. The main loss can dominate the shared gradients and push the
auxiliary output to a useless constant.

Several known problems look similar in spirit, and gradient isolation sits in
the same family of remedies:

- **Representation collapse in self-supervised learning.** Methods such as
  BYOL and SimSiam use a stop-gradient on one branch so that the network
  cannot satisfy its objective by producing a constant. Gradient isolation is
  also a stop-gradient, used here to protect an auxiliary output rather than a
  representation.
- **Gradient conflict in multi-task learning.** Methods such as GradNorm and
  PCGrad rebalance or project gradients when tasks pull shared parameters in
  different directions. Gradient isolation is simpler and more targeted: it
  removes one task's gradient from one module for one phase of training.
- **Posterior collapse in variational autoencoders** and **expert collapse in
  mixture-of-experts routing** are other cases where a component that is meant
  to carry information becomes uninformative because the rest of the network
  can manage without it. They are usually fixed by schedules or extra losses,
  which is close to the curriculum used here.

Whether gradient isolation helps in those settings has not been tested. The
shared lesson is that the *order and direction* in which gradients flow can
matter more than the choice of loss.

### Interpretability and trustworthiness

NeuroState was designed to be interpretable by construction: the boundary
output is meant to be a readable account of when the brain state changed. The
paper's sharpest lesson is that **an interpretable-looking output is not
automatically an interpretation.** A flat boundary head looks like a working
component in every summary statistic that training reports. Even a
non-flat one can track the wrong thing; here, partly the positions where
epochs are joined rather than physiology.

The paper therefore pairs every interpretability claim with a test that could
have failed: a shuffled-input null, transition versus non-transition windows,
contiguous versus spliced windows, seizure versus non-seizure windows. Some of
those tests came back negative, and the paper reports them. That practice,
checking an explanation against a null and against controls before trusting
it, applies to any interpretability method, from attention maps to concept
scores to circuit-level analyses.

### Medical AI

Clinical AI is increasingly asked not only to be accurate but to show its
reasoning in terms clinicians recognise. Two practical messages follow from
this work:

- **Accuracy is not evidence that the explanatory parts work.** A model can
  reach good accuracy while its "explanation" output carries nothing. Auditing
  the explanation separately, against a baseline of what an uninformative
  version would produce, should be part of evaluating a clinical model.
- **Honest scoping builds trust.** This repository lists what the evidence
  supports, what is preliminary, and which analyses came back negative. A
  clinical reader can see exactly where the boundaries of the claims sit.

This is research code. It is not a medical device and must not be used for
clinical decisions.

### Research practice

Most published work reports what worked. This paper reports ten things that
did not, in a controlled sweep, and treats that sweep as the main result.
Negative results of this kind save other researchers from repeating them, and
they make the one positive result more convincing: gradient isolation is not
one good idea among several, it is the only one of the eleven that worked.

---

## Results

Five training seeds, fixed data split, mean ± sample standard deviation. Every
value is regenerated from `results/` by `scripts/make_tables.py`, not
typed in by hand.

| Dataset | Acc | AUROC | κ | Sens. | Bnd Std |
|---|---|---|---|---|---|
| Sleep-EDF (5-class staging) | 0.698 ± 0.013 | — | 0.596 ± 0.018 | — | 0.026 ± 0.003 |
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

## Installation

```bash
git clone https://github.com/Yogarajan12/neurostate.git
cd neurostate
pip install -e .                  # add ".[preprocessing]" for MNE and ruptures
pytest -q                         # CPU, a few seconds
```

A CPU is enough for the tests, the demo and table regeneration. Reproducing
training needs a GPU; the published runs used L4, T4 and A100 cards, at
roughly 2.8 GPU-hours per Sleep-EDF seed and 1 hour per CHB-MIT seed.

## Usage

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

### Using gradient isolation elsewhere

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

## Datasets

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
src/neurostate/      model, ACBL losses, isolation, data, training, analyses
configs/             one YAML per dataset; variants/ reproduce table rows
scripts/             train, analyse boundaries, regenerate tables and figures
results/             result files behind every published number
demo/                synthetic CPU demo of the useful-when-flat property
docs/                method, collapse experiments, data, results, reproducibility
notebooks/           the notebooks that produced the published runs
tests/               mechanism, model, and table-provenance tests
assets/              figures used in this README
poster/              IEEE MLSP 2026 poster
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
- [`MODEL_CARD.md`](MODEL_CARD.md): intended use, evaluation, limitations
- [`CONTRIBUTING.md`](CONTRIBUTING.md): conventions, what not to change, and
  behaviour that looks like a bug but is deliberate

## Glossary

**Auxiliary head.** A second, smaller output added to a network alongside its
main prediction, trained with its own loss.

**Collapse.** When an output that should vary settles to a near-constant value
and stops carrying information.

**Epoch (EEG).** A 30-second chunk of recording, the unit clinicians label.
Not to be confused with a training epoch, one pass over the training data.

**Gradient.** The signal that tells each parameter which way to move to reduce
the error.

**Stop-gradient (detach).** An operation that lets a value pass forward
unchanged but blocks gradients from flowing back through it.

**Null.** What a statistic looks like when there is, by construction, nothing
to find. A result only means something if it clearly beats its null.

**Shortcut learning.** When a network solves its task through an easy cue
instead of the intended one.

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

This is research code. It is not a medical device and must not be used for
clinical decision-making.
