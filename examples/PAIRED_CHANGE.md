# Compare checkpoint advantages before and after adaptation

This example answers a model-selection question using four probability files. It directly compares the decision-minus-base gap before adaptation with the same gap after adaptation. Separate confidence intervals around the two gaps do not answer whether the gap changed.

The contrast and the four metrics are standard statistical quantities. The added utility is a reusable recipe that applies the same target IDs, source-separated view, stimulus/observer resampling plan, class order and coverage checks to all four predictors. It is not a new model architecture or training algorithm. This example does not claim that other frameworks cannot implement the same calculation with custom code.

After installing the evaluator, run the following from the attachment root with the bundled reference predictions.

```sh
python examples/paired_change_example.py \
  --bundle bundle \
  --protocol external/low-pass/source_nonoverlap \
  --before-base bundle/predictions/external/low-pass/qwen-untrained.npz \
  --before-decision bundle/predictions/external/low-pass/intern-untrained.npz \
  --after-base bundle/predictions/external/low-pass/qwen-human-low-pass-s0.npz \
  --after-decision bundle/predictions/external/low-pass/intern-human-low-pass-s0.npz \
  --output results/paired_change.json
```

Replace the four NPZ paths with a new matched base/decision pair and its adapted predictions to reuse the protocol. Each NPZ must contain `ids` and normalized natural-log probabilities in the evaluator's canonical 16-class order. The input readout and calibration remain fixed by source validation. No current test response enters a model input or temperature fit.

The report includes every arm, the pre-adaptation gap, the post-adaptation gap and the paired change. NLL, correctness kappa, wrong-label agreement and image-equal accuracy all retain their definitions. Every contrast uses the same 2000 resamples. External resampling clusters all phase variants from one original image. Undefined draws remain visible under the original policy.

For NLL, a positive change means that the decision checkpoint's relative performance decreased. For the other metrics, a negative change means a decrease. These changes can coexist with an absolute improvement of both models. They do not, by themselves, distinguish effects of human targets from effects of adaptation with other targets, or isolate changes in weights from the retained calibration procedure.

The completed study keeps both checkpoint pairs, all three source folds, all three training seeds and the source and two external views. Source comparisons reproduce the already archived human-versus-frozen interaction. The direct external intervals are the added evidence. Reused frozen predictions and overlapping views do not create independent replications.

This new example is available in the project and the analysis addendum. Previously generated review archives remain preserved; they have not been silently replaced or publicly released.
