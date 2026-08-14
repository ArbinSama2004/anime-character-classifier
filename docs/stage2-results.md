# Stage 2 — Model Results

Baseline model: **ResNet-18**, ImageNet pretrained, 224×224 input, trained on
360 images across 15 classes.

Raw numbers: [reports/resnet18-baseline_evaluation.json](reports/resnet18-baseline_evaluation.json)
and [reports/resnet18-baseline_threshold_curve.csv](reports/resnet18-baseline_threshold_curve.csv).

## Headline

| Metric | Value |
| --- | --- |
| Test top-1 accuracy | 0.907 |
| Test macro F1 | 0.904 |
| Accuracy when the model answers | 0.926 |
| End-to-end (correct **and** accepted) | 0.760 |
| CPU latency | 16.3 ms median |
| Checkpoint size | 42.7 MB |

Trained in 101 seconds on Apple Silicon (MPS), 29 epochs, early stopping at
epoch 21. Validation macro F1 0.833 vs test 0.904 — the test split came out
easier than validation, which at 75 and 78 images respectively is well within
what sampling noise produces.

## Transfer learning: both phases earned their place

| Point | Validation macro F1 |
| --- | --- |
| End of phase A — backbone frozen, head only (7,695 params, 0.07%) | 0.476 |
| End of phase B — `layer3`+`layer4` unfrozen (10,501,135 params, 94%) | **0.833** |

Frozen ImageNet features reach 48%. Adapting them to anime reaches 83%. That gap
is the argument for fine-tuning on this dataset: ImageNet filters are tuned for
photographic texture, and anime is flat-shaded line art, so the upper layers
genuinely need to change. `conv1`, `layer1` and `layer2` stay frozen throughout —
683,072 parameters of generic edge and texture detectors that 360 images cannot
improve and would only overfit.

## Classification

Every off-diagonal cell in the confusion matrix holds exactly **one** image.
There is no systematic confusion pair, so the weak per-class scores are
small-sample noise rather than a structural weakness.

The confusions that occur are plausible. `naruto-uzumaki → jiraiya` and
`shanks → kisuke-urahara` are blond-to-blond. `monkey-d-luffy ↔ shanks` and
`kisuke-urahara → monkey-d-luffy` reflect shared design lineage and straw-hat
silhouette. Nothing suggests a labelling problem.

Weakest classes: `naruto-uzumaki` (F1 0.67, n=4), `shanks` (0.67, n=5),
`monkey-d-luffy` (0.71, n=6). At four to six test images each, one error moves F1
by roughly 20 points, so these rankings should not be over-read.

## Rejection

Threshold **0.660**, temperature **0.605**, selected on the validation splits only.

| OOD category | n | Mean confidence | False acceptance |
| --- | --- | --- | --- |
| non-anime (people, animals) | 17 | 0.480 | 11.8% |
| other anime (Demon Slayer, JJK) | 17 | 0.448 | 11.8% |
| same series (Madara, Aizen, Yhwach…) | 29 | 0.553 | **31.0%** |

Aggregate false acceptance 0.206, false rejection 0.240, AUROC 0.842.

Same-series characters are nearly three times as likely to be wrongly accepted as
anything else — the expected failure mode, since they share art style, palette
and series conventions with the trained classes. **A single aggregate
false-acceptance rate hides this**, which is why the breakdown is reported.

## The threshold criterion was chosen on cost, not on Youden J

The first calibration used maximum Youden J, which weights a false rejection and
a false acceptance equally. On an earlier run of this pipeline that selected a
threshold of 0.925 and produced a false-rejection rate of 0.587 against a
false-acceptance rate of 0.032 — the system refused 59% of correct predictions to
prevent 3% of wrong ones, an 18:1 imbalance. For an application whose primary
feature is recognising a character, that makes the feature feel broken.

The criterion was changed to "lowest false rejection subject to false acceptance
≤ 0.40" (`--max-far 0.40`). This is a product decision about relative error cost,
not a parameter fitted to data; the threshold itself is selected on the
validation splits alone.

Two contributing factors are worth noting. Youden J implicitly assumes the OOD
validation set is representative of real uploads, but 51% of it is same-series
lookalikes — the hardest category, and not what a typical user submits. And
validation AUROC (0.750) sits below test AUROC (0.842), so the threshold is
fitted on the more pessimistic of the two samples.

## Provenance note

One raw image was removed from `naruto/Tsunade` after an initial training run: a
three-character scene (Orochimaru, Jiraiya, Tsunade) labelled as Tsunade, which
violates the "one prominent character" rule. The full pipeline —
preprocess, splits, train, calibrate, evaluate — was regenerated afterwards, so
the manifests in `data/splits/` reproduce from `data/raw/` as committed.

Test accuracy moved from 0.867 to 0.907 across that regeneration. Most of that is
new split membership rather than the removed image: 0.04 on 75 images is three
predictions.

## Architecture comparison

All three candidates were trained and their thresholds calibrated on the
validation splits. **The test split was evaluated for the selected model only**,
so the reported test numbers are measured once rather than searched over.

| Model | px | Val macro F1 | AUROC | CPU latency | Size | Params |
| --- | --- | --- | --- | --- | --- | --- |
| **resnet18-baseline** | 224 | 0.833 | 0.750 | **16.7 ms** | 42.7 MB | 11.2M |
| mobilenetv2-baseline | 224 | 0.826 | 0.771 | 29.0 ms | **8.8 MB** | 2.2M |
| resnet18-320 | 320 | **0.855** | 0.724 | 27.9 ms | 42.7 MB | 11.2M |

**Selected: ResNet-18 at 224.**

The three are statistically indistinguishable on accuracy — a 0.03 spread in
macro F1 across 78 validation images is about two predictions. The decision
therefore falls to deployment efficiency, where ResNet-18 is 1.7× faster than
either alternative.

Two findings worth recording:

**MobileNetV2 is slower than ResNet-18 on CPU here**, despite 5× fewer
parameters. Depthwise separable convolutions have low arithmetic intensity and
are memory-bandwidth bound; they win on the ARM mobile runtimes they were
designed for, while ResNet-18's dense convolutions map onto highly optimised GEMM
kernels under desktop PyTorch. MobileNetV2's remaining advantage is checkpoint
size, which affects container image size but not request latency.

**Higher input resolution did not pay for itself.** Training at 320px gained
+0.022 macro F1 for 1.7× the compute, so the ~31px effective face size implied by
letterboxing is not the binding constraint on accuracy. This closes the
resolution question raised during Stage 1.

End-to-end accuracy is deliberately not used for this comparison: each model sits
at a different threshold, so the metric conflates classifier quality with
operating-point choice.

## Limitations

- The test set holds 75 images, about five per class. Per-class precision and
  recall move by roughly 20 points on a single misclassification, and the 95%
  interval on 0.907 spans roughly 0.82–0.96.
- Rejection metrics come from 63 OOD test images. The false-acceptance rate
  carries roughly ±0.12 at 95% confidence, so 0.206 should be read as "somewhere
  around 8–33%".
- Same-series rejection, at 31% false acceptance, is the weakest part of the
  system and the most likely source of user-visible errors once deployed. It is
  unlikely to be fixed by threshold tuning alone; it would need training-time
  exposure to hard negatives or a different OOD scoring function.
- The architecture comparison rests on 78 validation images, where a 0.03
  difference in macro F1 is roughly two predictions. The selection is driven by
  latency, which is measured far more reliably than accuracy at this sample size.
