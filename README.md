<div align="center">

<h1>HumanDec</h1>

<h3>Are System One Decision Models Better Predictors of Human Visual Choices?</h3>

<p>Dengzhe Hou · Tohoku University</p>

<p>
  <a href="https://dengzhe-hou.github.io/HumanDec/#demo">Demo</a> ·
  <a href="https://dengzhe-hou.github.io/HumanDec/#results">Leaderboard</a> ·
  <a href="website/assets/HumanDec.pdf">Paper</a> ·
  <a href="https://dengzhe-hou.github.io/HumanDec/"><img src="website/assets/icons/homepage.svg" width="16" alt=""> Project page</a> ·
  <a href="https://huggingface.co/datasets/dengzhe-hou/HumanDec"><img src="website/assets/icons/huggingface.svg" width="16" alt=""> Dataset</a> ·
  <a href="LICENSE">MIT code</a>
</p>

<p><strong>Evaluate how well decision models predict the choices and misidentifications people make when images are degraded.</strong></p>

<a href="https://dengzhe-hou.github.io/HumanDec/#demo">
  <img src="website/assets/framework_overview.png" width="870" alt="HumanDec evaluation: source holdouts, matched adaptation and independent visual-choice testing">
</a>

</div>

## Highlights

- **Starting advantage.** The calibrated decision checkpoints have lower external human-choice NLL in all six starting settings.
- **After adaptation.** Training both checkpoints on human choices reduces or reverses the relative advantage in 16 of 18 paired contrasts. One change goes the other way and one interval contains zero.
- **Transfer depends on what is measured.** On source-nonoverlapping ImageNet16H, 29 of 36 intervals for overall NLL favor correct-label training and seven contain zero. When observers choose a wrong category, human-choice training matches that specific choice 2.15–2.71 percentage points more often across the three source holdouts.

## Contents

[Benchmark](#benchmark) · [Quick start](#quick-start) · [Model integration](#model-integration) · [Results](#results) · [Contributing](#contributing) · [Citation](#citation)

## Benchmark

| Evaluation | Source | What it tests |
| --- | --- | --- |
| Source holdouts | model-vs-human | Generalization to held-out low-pass, uniform-noise and sketch images, with original image sources separated |
| External transfer | ImageNet16H | Source-selected checkpoints and temperatures on the full and source-nonoverlapping external views |
| Within-experiment comparison | ImageNet16H | Human versus correct-label supervision with 3,840 training, 480 validation and 480 test images |
| Observer history | model-vs-human | Own, other and no-history predictions on matched target trials |

The core suite contains 12 protocols and 1,506 cached reference cases. The separate ImageNet16H control contains 24 fits and four unadapted references. The two model pairs are Qwen3.5-4B with Intern-Decision-4B and LFM2.5-VL-3B with d1-3B. Each model outputs probabilities for the same 16 object categories. [Protocol and metrics](PROTOCOL.md) · [Data sources](DATA_SOURCES.md)

## Quick start

Install Python 3.10+ and list the fixed protocols. Listing works with the source-linked release alone.

~~~sh
git clone https://github.com/dengzhe-hou/HumanDec.git
cd HumanDec
python -m pip install .
python -m hudec --bundle bundle list
~~~

To replay scores, follow [the upstream data import steps](DATA_ACCESS.md) and run one matched comparison on CPU.

~~~sh
python -m hudec --bundle bundle baseline \
  --case common-selection/internal/low-pass/qwen_human-seed0 \
  --case common-selection/internal/low-pass/qwen_correct-seed0 \
  --output results/replay.json
~~~

Open `results/replay.json` to inspect NLL, error consistency, wrong-category agreement, accuracy and the paired intervals. `--point-only` gives a fast check of the point estimates. Run the full command for the fixed 2,000 draws.

## Model integration

| Start from | Entry point |
| --- | --- |
| Saved 16-class probabilities | [Validate the prediction format](examples/PREDICTIONS.md) and run `score` |
| Two option orders of raw scores | [Replay a working adapter example](examples/NEW_MODEL.md) and fit temperature on source validation |
| Qwen3.5 or Intern-Decision weights already available locally | [Use the native adapter](examples/qwen_adapter.py) with the same prompt and option readout |
| An existing lmms-eval log | [Convert the option log-likelihoods](INTEGRATION.md#lmms-eval-日志转换) |
| Base and decision checkpoints before and after fine-tuning | [Run the matched checkpoint workflow](examples/DECISION_WORKFLOW.md) |

~~~sh
python -m hudec --bundle bundle score \
  --protocol internal/low-pass \
  --prediction my-model=predictions.npz \
  --output results/my-model.json
~~~

## Results

[Browse the leaderboard and full results](https://dengzhe-hou.github.io/HumanDec/#results) by protocol, model and seed. Sort reference point estimates within a selected evaluation. The [paired comparison reports](bundle/references/) retain the formal intervals.

The [additional within-ImageNet16H control](within16h/) supports lower NLL with human supervision in 10 of 12 paired intervals. The other two include zero. Its reported outcomes are NLL, accuracy and wrong-category agreement.

## Contributing

Use the [contribution guide](CONTRIBUTING.md) to add a model result, share an adapter, report a problem or propose a protocol. The guide includes a CPU replay, a result packaging command and the review requirements. [Open an issue](https://github.com/dengzhe-hou/HumanDec/issues/new/choose)

## Citation

~~~bibtex
@unpublished{hou2026humandec,
  title = {{HumanDec}: Are System One Decision Models Better Predictors of Human Visual Choices?},
  author = {Hou, Dengzhe},
  year = {2026},
  url = {https://dengzhe-hou.github.io/HumanDec/}
}
~~~

[Download BibTeX](CITATION.bib) · [Citation metadata](CITATION.cff) · [MIT software license](LICENSE)

Cite the [original behavioral studies](DATA_SOURCES.md) when using their data.
