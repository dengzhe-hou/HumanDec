# Contribute to HumanDec

Choose the entry that matches what you have. Use the published protocol and report any changes to inputs, prompts, readout or calibration.

| What you want to add | Start here |
| --- | --- |
| Scores from saved predictions | [Evaluate and package results](#evaluate-and-package-results) |
| A model or inference adapter | [New-model walkthrough](examples/NEW_MODEL.md) and [prediction format](examples/PREDICTIONS.md) |
| An integration with an existing scoring log | [lmms-eval conversion](INTEGRATION.md) |
| A problem with the evaluator or published result | [Report a problem](https://github.com/dengzhe-hou/HumanDec/issues/new?template=bug.yml) |
| A new experimental protocol | [Runnable task template](examples/NEW_PROTOCOL.md) and [propose a protocol](https://github.com/dengzhe-hou/HumanDec/issues/new?template=protocol.yml) |

## Evaluate and package results

Follow [data access](DATA_ACCESS.md) to restore the required human responses locally. Run the CPU example from the repository root. It scores predictions already provided by HumanDec, so it can be used to check installation and packaging.

~~~sh
python -m hudec --bundle bundle score \
  --protocol internal/low-pass \
  --prediction reference=bundle/predictions/internal/low-pass/qwen_human-s0.npz \
  --output results/reference.json

python tools/package_result.py \
  --model Qwen3.5-4B --revision HumanDec-0.4.4-reference \
  --supervision human --seed 0 --arm reference \
  --predictions bundle/predictions/internal/low-pass/qwen_human-s0.npz \
  --report results/reference.json --output results/reference.zip
~~~

For your own contribution, replace the prediction file and model metadata. The package contains `metadata.json`, the complete evaluator report and predictions. Keep each contribution on one fixed protocol. Run evaluation with all 2,000 resampling draws and keep undefined scores and their counts. [Example metadata](examples/contribution_metadata.json)

## Submit a pull request

1. Open a pull request with the model release or commit, the protocol, the supervision target, the training seed and a command that reproduces the prediction export. Document preprocessing, option scoring and temperature selection.
2. Include the packaged result and describe any deviations from the published protocol. Link any model weights by their upstream location. Keep original human responses and stimulus files with their source studies.
3. The maintainer replays the submission against the pinned protocol and confirms the reported outcome. For an accepted result, place the packaged artifacts in a subdirectory of `docs/community/`, add the contents of `metadata.json` to the `entries` array in [the community index](docs/community/results.json), and add a `report_path` such as `docs/community/my-model/low-pass/report.json` to that entry. The [project leaderboard](https://dengzhe-hou.github.io/HumanDec/#results) reads that index from the default branch and shows community results separately.

For an adapter change, include a runnable invocation and a sample output with all 16 scores. For a new protocol, describe the scientific comparison, the fixed splits, the prediction unit, the evaluator and how readers can obtain the data. Open the protocol proposal before adding evaluation code.
