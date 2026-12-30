# Startup Interviews Dataset and Classification Experiments

This thesis project studies how entrepreneurs express a passion for inventing, an intention to grow their business, and a commitment to circular economy practices. Each passage receives three binary labels. A passage can support more than one label.

| CSV field | English term | German term |
| --- | --- | --- |
| `label_ip` | Invention Passion (IP) | Erfindungsleidenschaft |
| `label_go` | Growth Orientation (GO) | Wachstumsorientierung |
| `label_ceo` | Circular Economy Orientation (CE_O) | Kreislaufwirtschaftsorientierung |

The project starts with [Glavin001/startup-interviews](https://huggingface.co/datasets/Glavin001/startup-interviews) and provides scripts to prepare an annotation CSV, train a baseline, and compare classifiers. For the v9 experiments and the record of human review, see [Section 4](#4-fuzzy-rules-and-model-retraining).

## Data scope and limitations

The original English dataset contains 554 excerpts from podcasts and entrepreneurship interviews. Each record has five fields called `instruction`, `input`, `output`, `title`, and `start`. Some speakers have not been verified as founders. Use this collection to pilot the coding scheme and test the workflow. Before using it as a final thesis corpus or validation set, review the sources to establish how well they represent founder communication.

The source dataset uses the `CC-BY-NC-2.0` license, which requires attribution and prohibits commercial use. The download script pins the dataset revision. The source JSONL file and working datasets are stored under `data/`. Do not upload personal information or texts with unclear licensing terms to public services.

## 1. Set up the environment and prepare an annotation template

Run the following commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 prepare_startup_interviews.py --output data/startup_interviews/annotation_new.csv
```

The script downloads the pinned source file to `data/startup_interviews/raw/train.jsonl` if it is missing. It never overwrites an existing annotation CSV. The example uses a new filename because the repository already contains the default file, `data/startup_interviews/annotation_template.csv`.

For each passage, enter `1` for present or `0` for absent in each of the three label columns. Leave a cell blank if you cannot decide. The baseline excludes rows with any missing label. Fill in `annotator` and `review_notes` as well.

The script creates blank labels for human annotation. Prepare coding guidelines and examples separately, and assess agreement between independent annotators.

## 2. Train the SVM baseline

```bash
python3 -m pip install -r requirements.txt
python3 train_baseline.py --output-dir outputs/startup_interviews_run
```

By default, the script reads `data/startup_interviews/annotation_template.csv`. To train on a newly annotated file, pass its path with `--input`.

The baseline trains a linear support vector machine (SVM) for each label using TF-IDF features from word unigrams and bigrams. It splits source groups approximately 80/20 between training and testing, keeping passages with the same `title` together. Each label must have both positive and negative examples in the training set.

The example writes two main files.

- `outputs/startup_interviews_run/metrics.json` reports precision, recall, F1, and accuracy for each label, exact-match accuracy across all three labels, and the most discriminative terms.
- `outputs/startup_interviews_run/startup_interviews_svm.joblib` contains the trained model.

Use `--seed` to set the random seed and `--test-size` to change the fraction of source groups held out for testing. Results on a small, selected sample are exploratory. Claims about generalization require a documented sampling plan, coding guidelines, an assessment of annotator agreement, and external validation with no overlap between training and test sources.

## 3. Compare circular economy orientation models

Install the BERT dependencies in addition to the baseline requirements. The examples below use new output directories to preserve the results already in the repository. Choose another unused path for each subsequent run.

```bash
python3 -m pip install -r requirements_bert.txt
python3 compare_ceo.py --output-dir outputs/ce_o_model_comparison_run
```

The comparison uses the same saved train/test split for the SVM, Random Forest, and BERT models. By default, the script reads the baseline model and split manifest from `outputs/startup_interviews_svm_v4/` and the labeled data and CE_O training and test CSVs from `data/startup_interviews/`. Use `--baseline-dir` to select a different baseline directory. The default output directory is `outputs/ce_o_model_comparison/`. Use `--skip-bert` to run the comparison without BERT.

### Tune the SVM and Random Forest

```bash
python3 compare_ceo.py --tune --output-dir outputs/ce_o_tuned_run
```

Grouped cross-validation compares word and character features and values of `C` for the SVM, and tree depth and dimensionality reduction with singular value decomposition (SVD) for Random Forest. Each fold fits TF-IDF and, where applicable, SVD on its training portion. The script selects model settings and decision thresholds using CE_O F1 from out-of-fold predictions on the training data. The previously inspected test split serves as a development set.

- `metrics.json` records all candidates, the selected settings, and token lengths when BERT runs.
- `error_analysis.csv` lists false positives and false negatives with their source texts.
- For a saved tuned model, use its `score_method` and predict a positive label when the score is at least `decision_threshold`.

### Compare BERT input lengths

```bash
python3 compare_ceo.py --bert-length-study --output-dir outputs/ce_o_bert_lengths_run
```

The three variants use the same frozen BERT encoder and train logistic regression on the same examples. They process the first 256 tokens, the first 512 tokens, or the full answer. The full-answer variant splits the text into 256-token windows with an overlap of 64 content tokens. It averages the window embeddings to make one prediction per answer.

The saved results in `outputs/ce_o_bert_lengths/metrics.json` cover the real and synthetic test sets and the subset of real answers longer than 256 tokens. The file `test_predictions.csv` contains answer lengths, predictions, and model scores. Saved models include the logistic regression classifier and preprocessing settings. Inference requires the same BERT encoder.

### Test question context and fine-tune BERT

Run the two CE_O experiments separately.

```bash
python3 bert_ceo_experiments.py context --output-dir outputs/ce_o_bert_context_run
python3 bert_ceo_experiments.py finetune --save-model --output-dir outputs/ce_o_bert_finetune_run
```

**Question context.** This experiment uses frozen BERT embeddings and logistic regression. When the `instruction` field contains a question, BERT receives the question and answer as separate segments. The question can use up to 48 content tokens within a total budget of 256 tokens. If there is no question, the model uses the answer alone. The report also counts positive CE_O test examples with a question.

**Fine-tuning.** This experiment uses a class-weighted loss and a learning rate of `2e-5`. It compares one, two, and three epochs using CE_O F1 on a validation split whose sources are separate from the training sources. It then trains on the full training set with two different random seeds and reports test results for both runs. The `--save-model` flag saves the BERT model and tokenizer from the first run.

Both experiments write `metrics.json` and `test_predictions.csv`. The default directories are `outputs/ce_o_bert_context/` and `outputs/ce_o_bert_finetune/`.

The repository stores trained BERT weights with [Git LFS](https://git-lfs.com/). After installing Git LFS, run the following commands in a new clone to download the weights.

```bash
git lfs install
git lfs pull
```

## 4. Fuzzy rules and model retraining

With both sets of dependencies installed, run the v9 comparison in a new directory.

```bash
python3 compare_fuzzy.py --output-dir outputs/fuzzy_v9_run
```

[`fuzzy_rules.py`](fuzzy_rules.py) implements a zero-order Sugeno fuzzy inference system for each label. Linguistic cues have membership values between 0 and 1. The system multiplies memberships for AND, takes the maximum for OR, and uses the highest-scoring sentence or segment as the passage score. Rule outputs follow the [pilot scale](data/startup_interviews/ip_ceo_fuzzy_pilot.md) of 0, 0.33, 0.67, and 1. The standalone classifier uses a fixed threshold of 0.5.

- **IP** scores highly when language about inventing appears alongside positive emotion or an inventor identity. An invention cue alone scores at most 0.33.
- **GO** scores highly when growth language appears alongside a future intention. Past growth alone scores 0.
- **CE_O** scores highly for concrete circular economy practices. General sustainability claims or tentative plans such as “we are exploring” receive a low score of 0.33 when the corresponding cues are fully active.

The authors derived the cue lists from the coding criteria and revised them once after reviewing errors on the v9 training rows. They report freezing the rules in a separate commit before scoring the test set.

The experiment evaluates the rules on their own and adds the passage score and cue memberships as features for the SVM, Random Forest, and frozen BERT with logistic regression (BERT + LR). The training folds from v9 determine the model settings and thresholds. Each run checks that the models without fuzzy features reproduce the saved v9 test predictions exactly.

The repository includes the following results under `outputs/fuzzy_v9/`.

- [Model comparison](outputs/fuzzy_v9/model_comparison.csv) reports scores on the v9 test split (168 rows) and the two external pilot sets combined (54 passages).
- [Fuzzy evidence](outputs/fuzzy_v9/fuzzy_evidence.csv) records the selected sentence or segment and cue memberships for each decision.

The comparison script regenerates `fuzzy_models.joblib`. This file is about 70 MB and is excluded from the repository.

### AI-assisted labeling and human review

ChatGPT supplied some of the v9 labels and all initial labels for the external pilots. The authors also used AI assistance to write the fuzzy rules. The data files use `ai_completed` for rows with missing labels filled in by AI and `ai_labeled` for rows labeled entirely by AI. The external data also use `single_ai_review` to record how the initial labels were assigned.

Nazlı Demir and Eylül Önsal reviewed the AI-generated labels for 173 rows in v9 and 54 external passages. Nazlı Demir reviewed the first 114 texts on November 29, 2026. Eylül Önsal reviewed the remaining 113 on November 30, 2026. The authors reported that no labels needed correction. They divided the texts between them, so the review did not measure agreement between independent annotators.

The [label review record](data/startup_interviews/label_review_v1.csv) was compiled on December 30, 2026, based on the authors’ account. The v9 labels match those in the v8 table added to the repository on November 28, 2026.

### Limitations

Positive examples are scarce, and most 95% confidence intervals for differences in F1 include zero. Shared interpretations in the AI-assisted labeling and rule design may account for some of the agreement. Revising rules after inspecting training errors can also make out-of-fold scores for the fuzzy models optimistic. If the rules change in response to test errors, evaluate the revised system on a new, human-labeled test set.

## 5. Coding guidance

Base each label on explicit evidence in the passage. A company's identity or industry alone is insufficient. For example, mentioning a recycling company does not by itself justify `label_ceo=1`.

Record borderline cases and refine the guidelines using the literature and feedback from the thesis supervisor. These instructions provide a starting point for annotation. They do not constitute a validated psychometric scale or a theoretical codebook.
