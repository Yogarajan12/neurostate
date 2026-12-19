# Why this matters beyond this paper

A companion to the README. The points below explain why the questions the paper raises are relevant more widely. The
paper's claims are scoped to the EEG settings it measured; where a connection
to other work is drawn here, it is a connection worth testing, not a result
the paper has shown.

## Brain signal processing and EEG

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

## Transformers and attention

Attention masks are a common way to give transformers structure: which tokens
may look at which. This work shows a trap in learned masks. If the mask
degrades into something that is still a reasonable default (here, a simple
distance decay), the network has no reason to make it more informative. The
same question applies to any model where a learned module produces a mask,
bias or routing signal for attention: is the learned version doing better
than its own flat fallback?

## Machine learning optimisation and multi-task learning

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

## Interpretability and trustworthiness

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

## Medical AI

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

## Research practice

Most published work reports what worked. This paper reports ten things that
did not, in a controlled sweep, and treats that sweep as the main result.
Negative results of this kind save other researchers from repeating them, and
they make the one positive result more convincing: gradient isolation is not
one good idea among several, it is the only one of the eleven that worked.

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
