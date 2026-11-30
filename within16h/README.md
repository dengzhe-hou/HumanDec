# Within-ImageNet16H results

All 24 fits completed three epochs and 1,440 updates and passed evaluation acceptance. Four unadapted references give 28 scored arms. The original full-precision RESULTS_ALL_FOUR_METRICS.json and paired-change records remain unchanged.

The reported metrics for this control are NLL, accuracy and wrong-category agreement. κ values are retained in the original JSON, but not reported. See KAPPA_DIAGNOSTIC.json for the small-group resampling behavior. This choice does not change the core suite's four metrics.

Human-minus-correct NLL favors human supervision in 10 of 12 intervals. Two contain zero. The paired adaptation change J is positive in 11 of 12 intervals and one contains zero. Final zero-containing checkpoint gaps do not establish equivalence. All human-minus-correct secondary-metric intervals contain zero.

The test set has 480 images, 2,904 trials and 145 observers. Original sources are disjoint across splits, while observers may overlap. The split is specific to this control.

The predictions/ directory contains probability files for all 28 arms. splits/ contains portable image/source metadata without machine-local image paths. scoring_bundle/ provides the separate fixed resampling plan. The original core catalog remains at 1,506 cases and 12 protocols.
