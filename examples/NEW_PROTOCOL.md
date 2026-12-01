# Add a visual-choice task

Start with the sample to verify that HumanDec can read your items, observer responses, and predictions. The sample uses synthetic responses and probabilities. Its scores verify the workflow.

## Run the sample

From the repository root, with HumanDec and NumPy installed, run these commands.

~~~sh
python -m examples.new_protocol \
  --spec examples/data/new_protocol.json \
  --output results/new-task

python -m hudec --bundle results/new-task score \
  --protocol local/visual-choice \
  --prediction human_like=results/new-task/predictions/human_like.npz \
  --prediction label_like=results/new-task/predictions/label_like.npz \
  --contrast human_like,label_like \
  --output results/new-task/report.json
~~~

The report gives four metrics, coverage, and paired intervals from 2,000 resamples. Some toy draws lack jointly wrong responses, so the agreement interval can be null. The JSON gives the number of undefined draws.

## Adapt it to your task

1. Copy [the input specification](data/new_protocol.json) and replace the items, trials and resampling seed. Remove the sample synthetic predictions. Keep the local input with your authorized data.
2. Give each item a stable ID, its original-image ID, one of the 16 category labels, a condition, an image path relative to your image root, and a fixed split. Different transformations of the same original image must share a source ID and a split.
3. Give each trial a stable ID, an item ID, a de-identified observer ID, and one observed choice. Form the splits before evaluating your model. Record how you obtained the stimuli and responses and which files can be shared.
4. Save a prediction row for every test item in [the existing prediction format](PREDICTIONS.md). Use the canonical category order and fit any checkpoint or temperature selection on the validation split. The bundle exposes the same stimulus request structure as the [new-model walkthrough](NEW_MODEL.md).
5. Run the scoring command with your two prediction files. Document the metric definitions, resampling units, fixed splits, and any changes to inputs or model readout in [your protocol proposal](https://github.com/dengzhe-hou/HumanDec/issues/new?template=protocol.yml).

This template implements a stimulus-level, 16-choice task. It resamples original images and observers independently with replacement. For a different sampling design, specify the intended units in the proposal and supply a fixed plan matching the scorer's stimulus and observer order.
