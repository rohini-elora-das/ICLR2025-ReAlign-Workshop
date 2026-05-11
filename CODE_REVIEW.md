# Code Review Notes

## Main Findings

- `train_embedding_w_triplet_loss.py` is not the reliable entry point. It points to a missing `zeroth_order_question.csv`, stores `use_bert` from an outer/global variable inside `TripletDataset`, and calls `train_embeddings(...)` without the required `use_bert` argument.
- `train_test.py` computes both "before" and "after" embeddings after training with the same trained projection, so it cannot support a real before/after claim.
- `train_emb_w_triplet_loss.py` is closer, but it creates a temporary projection for the before state and a separate projection inside training. This makes before/after comparisons depend on two different random projection heads.
- `gen_triplet_for_llm_get_answer.py` does not actually query an LLM; it creates random class-based triplets and writes them as if they were responses.
- `triplet_ollama_model.py` queries Ollama and produces the correct `anchor/pos/neg` structure, but it uses a missing default input file and brittle response parsing.
- The `tom_triplet*.py` files are useful prototypes, but they are fixed demo scripts with hardcoded paragraphs rather than reproducible paper-style experiments.

## Consolidated Entry Point

Use `triplet_alignment_pipeline.py`.

It fixes the experiment structure:

1. load story rows with `id`, `text` or `story`, and `label`,
2. load triplet judgments with `anchor_text`, `pos_text`, and `neg_text`,
3. encode all stories with frozen DistilBERT,
4. evaluate the initial projection,
5. train the same projection with triplet loss,
6. evaluate the trained projection,
7. write plots, metrics, and the trained projection.

## Verification

Smoke test on `llama3.2_0th_triplet_responses.csv`, 3 epochs:

- triplet preference accuracy: `0.35 -> 0.80`
- triplet margin accuracy: `0.25 -> 0.60`
- mean triplet hinge loss: `1.47 -> 0.45`

Larger run on `triplet_responses.csv`, 10 epochs:

- triplet preference accuracy: `0.42 -> 0.89`
- triplet margin accuracy: `0.25 -> 0.69`
- mean triplet hinge loss: `1.54 -> 0.29`

These checks support the paper's mechanical claim that triplet-loss training remaps embeddings to satisfy the collected ordinal similarity judgments. The stronger human-alignment claim still depends on the provenance of the triplet file: human judgments, LLaMA judgments, and DeepSeek judgments should be kept as separate CSVs and reported separately.

