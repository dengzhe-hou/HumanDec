# Cached readout example

These are already recorded, uncalibrated forward and reverse option-order scores from the full Qwen human-choice fit with frozen vision, low-pass, seed0, and a three-epoch budget. They cover all 1662 source-validation, 1280 held-out and 4800 independent images. No images, model weights, current response targets or new GPU outputs are stored in this file. Replaying it validates the interface and reproduces existing predictions. It is not a new model or new inference experiment.

Each array is in the canonical category order. The replay adapter returns columns in the displayed order so that the complete pipeline exercises reverse-order recovery and source calibration. Original source studies retain attribution under DATA_SOURCES.md.
