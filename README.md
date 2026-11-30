# HumanDec

### HumanDec: Are System One Decision Models Better Predictors of Human Visual Choices?

Dengzhe Hou · Tohoku University

[Paper PDF](website/assets/HumanDec.pdf) · <a href="https://dengzhe-hou.github.io/HumanDec/"><img src="website/assets/icons/homepage.svg" width="15" alt=""> Project homepage</a> · <a href="https://huggingface.co/datasets/dengzhe-hou/HumanDec"><img src="website/assets/icons/huggingface.svg" width="15" alt=""> Hugging Face</a> · [Protocol](PROTOCOL.md)

HumanDec separates the starting performance of a decision checkpoint, the benefit of human-choice supervision and transfer to another visual experiment. It provides matched checkpoint comparisons, fixed source-separated splits, reference predictions and scoring.

HumanDec provides a source-linked release of the evaluation suite and its reference results.

## What the experiments ask

| Question | Matched comparison | Evidence |
| --- | --- | --- |
| Which checkpoint starts closer to human choices? | Qwen3.5-4B / Intern-Decision-4B and LFM2.5-VL-3B / d1-3B | Before adaptation, with source-validation temperature calibration |
| Does human supervision add information? | Human choices against correct labels, class averages, teacher targets and shuffled human targets | Source-separated low-pass, uniform-noise and sketch holdouts |
| Does the benefit transfer? | Source-selected models and temperatures on ImageNet16H | Full and source-nonoverlapping external views |

## Main findings

- Under source-validation temperature calibration, decision checkpoints have lower external human-choice NLL in all six starting-gap settings.
- Human-choice adaptation reduces or reverses this relative advantage in 16 of 18 directly paired contrasts. One shift is opposite and one contains zero.
- Human labels carry image-specific information beyond the tested alternatives. Under common selection, 31 of 36 source-test NLL intervals favor human supervision and five contain zero.
- This supervision benefit transfers incompletely. On source-nonoverlapping external data, 29 of 36 NLL intervals favor correct-label training and seven contain zero.

These are related configurations, not independent experiments. Calibration can change starting rankings. A smaller decision-minus-base gap does not necessarily mean the decision checkpoint itself deteriorated.

![Paired starting gaps, adapted gaps and changes](website/assets/decision_before_after.png)

## Quick start

Saved-prediction scoring needs Python 3.10 or newer and NumPy. It uses the original study responses. See [data access and reproduction](DATA_ACCESS.md) for the import step before calculating scores.

~~~sh
git clone https://github.com/dengzhe-hou/HumanDec.git
cd HumanDec
python -m pip install .
python -m hudec --bundle bundle list
~~~

After importing the study responses, run

~~~sh
python -m hudec --bundle bundle baseline \
  --case common-selection/internal/low-pass/qwen_human-seed0 \
  --case common-selection/internal/low-pass/qwen_correct-seed0 \
  --output results/replay.json
~~~

The full command reports human-choice NLL, error consistency κ, wrong-category agreement and image-equal accuracy with the fixed 2,000 paired resampling draws. For a fast point-estimate check, add --point-only. This fast check does not replace the formal intervals.

## Use your own model

[The integration example](examples/NEW_MODEL.md) takes a function returning 16-category raw scores, calibrates on source validation and saves order-averaged probabilities. [Prediction format](examples/PREDICTIONS.md) documents normalized log probabilities and category order.

~~~sh
python -m hudec --bundle bundle score \
  --protocol external/low-pass/source_nonoverlap \
  --prediction my_model=predictions.npz \
  --output results/my_model.json
~~~

[The decision workflow](examples/DECISION_WORKFLOW.md) compares four saved predictions from the base and decision checkpoints before and after adaptation. [Visual-input controls](examples/VISUAL_INPUTS.md), [training checks](examples/TRAINING_CHECKS.md) and [connector checks](examples/CONNECTOR_CHECKS.md) provide the additional matched comparisons.

## What is included

| Material | Scope |
| --- | --- |
| Core suite 0.4.4 | 12 protocols and 1,506 cached scoring cases |
| Main group-level training | 126 fits, with all tested supervision targets and three seeds |
| Training-setting checks | 32 factorial configurations and 16 repetitions |
| Connector control | Eight fits and 24 reference scoring cases |
| Trained observer history | Three complete fits on the same 5,078 target trials |
| New within-ImageNet16H control | 24 fits, four unadapted references and a separate source split |

Cached cases, training fits and evaluation protocols are different counts. The original core catalog remains unchanged.

## New within-ImageNet16H control

The arXiv preparation adds four checkpoints × two targets × three seeds, trained for three complete epochs. The split contains 3,840 training, 480 validation and 480 test images, with each original source and its four phase variants kept together.

Human supervision has lower NLL in 10 of 12 paired intervals and two contain zero. The directly paired change in the decision-minus-base NLL gap is positive in 11 of 12 intervals and one contains zero. After human-choice adaptation all six final NLL-gap intervals contain zero, which does not establish equivalence.

All 12 human-minus-correct-label accuracy intervals and all 12 wrong-category-agreement intervals contain zero. This control reports NLL, accuracy and wrong-category agreement. Per-observer-condition groups have a median of five test trials, and source resampling shifts the per-group κ distribution away from its point estimate. Its κ records are retained unchanged in the raw numerical files but are not reported.

[All within-experiment numerical records](within16h/) and [the paper](website/assets/HumanDec.pdf) retain every model, target and seed. The new control is separate from the 12-protocol, 1,506-case core catalog.

## Project page and Hugging Face

The [project homepage](https://dengzhe-hou.github.io/HumanDec/) provides the paper and a filterable results table. The [Hugging Face dataset](https://huggingface.co/datasets/dengzhe-hou/HumanDec) hosts the source-linked release and dataset card.

## Data sources

The suite uses model-vs-human and ImageNet16H. It is not a newly collected human dataset. Source identifiers, protocols and notices remain attributed to their original studies. Stimulus images and model weights are not distributed in this package. See [data sources](DATA_SOURCES.md) and [source notices](source_notices/).

## Citation

~~~bibtex
@unpublished{hou2026hudec,
  title = {HumanDec: Are System One Decision Models Better Predictors of Human Visual Choices?},
  author = {Hou, Dengzhe},
  year = {2026}
}
~~~

[CITATION.cff](CITATION.cff) provides repository metadata.

## License

The [MIT License](LICENSE) applies to HumanDec's original software. The paper and third-party materials retain their respective terms.

The [upstream data access notes](DATA_ACCESS.md) identify the original study sources.
