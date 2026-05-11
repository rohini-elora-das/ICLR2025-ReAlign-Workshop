# Triplet-Based Representation Alignment for Theory-of-Mind Stories

Code to reproduce the results presented in "REPRESENTATION-ALIGNMENT IN THEORY-OF-MIND
TASKS ACROSS LANGUAGE MODELS/AGENTS" in ICLR 2025 ReAlign Workshop.

Collect triplet similarity judgments over Theory-of-Mind stories, train a projection over frozen language-model embeddings with triplet loss, and inspect the resulting distance matrices for conceptual clustering.

## Pipeline

1. Load ToM stories from `updated_stories_with_charactors.csv` or a smaller demo set from `stories.csv`.
2. Load triplet judgments from one of the response CSVs. Each row states that `anchor_text` should be closer to `pos_text` than to `neg_text`.
3. Encode stories with frozen `distilbert-base-uncased`.
4. Train only a small projection head using margin triplet loss.
5. Save before/after distance matrices, PCA plots, a loss curve, and numeric metrics.

## Run

```bash
python triplet_alignment_pipeline.py \
  --stories updated_stories_with_charactors.csv \
  --triplets triplet_responses.csv \
  --output-dir outputs/human_or_agent_triplets \
  --epochs 25
```

If your Hugging Face cache already contains DistilBERT, this runs offline by default. Add `--allow-downloads` to let Transformers fetch missing model files.

## Useful Alternatives

```bash
# Existing LLaMA 3.2 zeroth-order responses
python triplet_alignment_pipeline.py --triplets llama3.2_0th_triplet_responses.csv --output-dir outputs/llama32_0th

# Original small animal/plant/earth demo
python triplet_alignment_pipeline.py --stories stories.csv --triplets triplet_responses.csv --output-dir outputs/demo
```

## Interpreting Success

The paper's claim is not merely that loss decreases. A useful run should show:

- higher triplet preference accuracy after training,
- higher margin-satisfied triplet accuracy after training,
- lower same-label mean distance relative to different-label mean distance,
- distance matrices whose block structure reflects ToM class labels rather than near-duplicate surface text.

The script writes these checks to `metrics.json`.

## Verified Runs

The consolidated pipeline was checked locally with the bundled `tomenv` environment.

```bash
./tomenv/bin/python triplet_alignment_pipeline.py \
  --epochs 10 \
  --batch-size 16 \
  --triplets triplet_responses.csv \
  --output-dir outputs/full_triplet_responses_10ep
```

This run improved triplet preference accuracy from `0.42` to `0.89`, margin accuracy from `0.25` to `0.69`, and mean triplet hinge loss from `1.54` to `0.29`.

Use `--no-plots` when you only want metrics and the trained projection.
