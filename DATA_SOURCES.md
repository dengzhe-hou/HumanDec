# Data access and reproduction

HumanDec reuses two previously released behavioral experiments. Geirhos et al. provide the [model-vs-human trial CSVs](https://github.com/bethgelab/model-vs-human/tree/79ed7cd1d9ac3a114e71b6638f0a98bdd627316c/raw-data). Steyvers et al. provide the [ImageNet16H project](https://osf.io/2ntrf/) and the [preprocessed human-only CSV used here](https://osf.io/download/75u26/). Cite the original studies in addition to HumanDec.

The source-linked package supplies fixed split and stimulus identifiers, paired resampling indices, HumanDec predictions and numerical summaries. The original human responses and per-image human vote counts are reconstructed locally from the study authors' files. No images or model weights are needed to reproduce scores from the saved predictions. For new inference, obtain the stimuli from the source projects under their respective terms.

From the extracted package, install HumanDec with `python -m pip install .`. Fetch model-vs-human from the pinned revision above, then run:

~~~sh
python -m tools.restore_upstream \
  --mvh-raw-data /path/to/model-vs-human/raw-data \
  --imagenet16h-csv /path/to/human_only_classification_6per_img_preprocessed.csv
~~~

You may provide either input on its own. The helper writes locally to the extracted package and preserves the original fixed splits, stimuli order, and resampling plans. It does not fetch files automatically. After preparing the data, run:

~~~sh
python -m hudec --bundle bundle baseline \
  --case common-selection/internal/low-pass/qwen_human-seed0 \
  --case common-selection/internal/low-pass/qwen_correct-seed0 \
  --output results/replay_source.json

python -m hudec --bundle bundle baseline \
  --case common-selection/external/low-pass/source_nonoverlap/qwen_human-seed0 \
  --case common-selection/external/low-pass/source_nonoverlap/qwen_correct-seed0 \
  --output results/replay_external.json

python examples/replay_within16h.py --root bundle/within16h --output results/replay_within16h.json
~~~

The baseline commands retain all four metrics. The within-ImageNet16H reporting command displays the three measures reported for that control in the paper. The original four-metric numerical records are preserved in `bundle/within16h/`. Add `--point-only` for a quick check with no intervals.
