<div align="center">

<h1>
  <img src="https://dengzhe-hou.github.io/HumanDec/assets/readme-title.png" width="56%" alt="HumanDec"><br>
  <sub>Predicting human visual choices</sub>
</h1>

<p>
  <a href="LICENSE"><img alt="MITNC-1.0 software license" src="https://img.shields.io/badge/License-MITNC--1.0-335a91"></a>
  <a href="https://arxiv.org/abs/2611.41675"><img alt="HumanDec preprint on arXiv" src="https://img.shields.io/badge/arXiv-2611.41675-a4414d?logo=arxiv"></a>
  <a href="https://dengzhe-hou.github.io/HumanDec/"><img alt="HumanDec project homepage" src="https://img.shields.io/badge/HumanDec-Project_page-335a91"></a>
  <a href="https://dengzhe-hou.github.io/HumanDec/#results"><img alt="HumanDec Leaderboard" src="https://img.shields.io/badge/Leaderboard-Results-377251"></a>
  <a href="https://huggingface.co/datasets/dengzhe-hou/HumanDec"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/Hugging_Face-Dataset-ffd21e?logo=huggingface"></a>
</p>

<p><strong>Compare which models predict people's choices and mistakes on the same degraded images.</strong></p>

<table>
<tr><td width="720">
  <a href="https://dengzhe-hou.github.io/HumanDec/#demo">
    <img src="https://dengzhe-hou.github.io/HumanDec/assets/demo-poster.png" width="720" alt="Play the 42-second HumanDec walkthrough">
  </a>
</td></tr>
</table>

<p><a href="https://dengzhe-hou.github.io/HumanDec/#demo">Watch the 42-second walkthrough</a></p>

</div>

> **HumanDec: Are System One Decision Models Better Predictors of Human Visual Choices?**<br>
> Dengzhe Hou<br>
> Tohoku University

---

## Updates

- **December 1, 2026** · Published the [arXiv preprint](https://arxiv.org/abs/2611.41675). Added the live leaderboard walkthrough and organized the public repository.
- **November 30, 2026** · Released the evaluation suite, source-linked dataset and project homepage.

---

## Highlights

- **Starting advantage.** The calibrated decision checkpoints have lower external human-choice NLL in all six starting settings.
- **After adaptation.** Training both checkpoints on human choices reduces or reverses the relative advantage in 16 of 18 paired contrasts. One change goes the other way and one interval contains zero.
- **Transfer depends on what is measured.** On source-nonoverlapping ImageNet16H, 29 of 36 intervals for overall NLL favor correct-label training and seven contain zero. When observers choose a wrong category, human-choice training matches that specific choice 2.15–2.71 percentage points more often across the three source holdouts.

---

## Table of contents

- [Introduction](#introduction)
- [Benchmark](#benchmark)
- [Quick start](#quick-start)
- [Model integration](#model-integration)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [Citation](#citation)

---

## Introduction

HumanDec asks which checkpoints most closely predict human visual choices before and after fine-tuning. The same scoring protocol compares human-choice and correct-label training on source holdouts and on ImageNet16H. The [project homepage](https://dengzhe-hou.github.io/HumanDec/) lets you switch the training target and inspect scores for one fixed evaluation at a time.

<div align="center">
  <img src="https://dengzhe-hou.github.io/HumanDec/assets/framework_overview.png" width="92%" alt="Source-separated holdouts, matched fine-tuning and external transfer evaluation">
</div>

---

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

The [additional within-ImageNet16H control](bundle/within16h/) supports lower NLL with human supervision in 10 of 12 paired intervals. The other two include zero. Its reported outcomes are NLL, accuracy and wrong-category agreement.

## Repository layout

| Folder | What it contains |
| --- | --- |
| [bundle](bundle/) | Fixed splits, reference predictions, full results and the [within-ImageNet16H control](bundle/within16h/) |
| [hudec](hudec/) | Evaluator and scoring commands |
| [examples](examples/) | Model adapters, prediction formats and replay commands |
| [tools](tools/) | Upstream data import and contribution packaging |
| [docs](docs/) | Source notices and the reviewed community results index |

The [website branch](https://github.com/dengzhe-hou/HumanDec/tree/gh-pages) serves the project homepage and hosts the paper and demo assets.

---

## Contributing

Use the [contribution guide](CONTRIBUTING.md) to add a model result, share an adapter, report a problem or propose a protocol. The guide includes a CPU replay, result packaging and review requirements. Use the [new task template](examples/NEW_PROTOCOL.md) to prepare and score your own visual-choice protocol. [Open an issue](https://github.com/dengzhe-hou/HumanDec/issues/new/choose)

## Citation

~~~bibtex
@misc{hou2026humandec,
  title = {{HumanDec}: Are System One Decision Models Better Predictors of Human Visual Choices?},
  author = {Hou, Dengzhe},
  year = {2026},
  eprint = {2611.41675},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2611.41675}
}
~~~

[Download BibTeX](CITATION.bib) · [Citation metadata](CITATION.cff) · [MITNC-1.0 software license](LICENSE)

Cite the [original behavioral studies](DATA_SOURCES.md) when using their data.

## License scope

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) applies only to Dengzhe Hou’s original software in this revision and subsequent revisions carrying this notice. Earlier releases and snapshots retain their original terms. This notice excludes joint works, third-party material and separately licensed files.
