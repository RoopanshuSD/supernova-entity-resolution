# SuperNova

Business entity resolution for the **Amazon ML Challenge 2026**. SuperNova links reference business records from Source 1 to duplicate records in Sources 2 and 3 across the US, India, and France. It uses names and addresses from the supplied data to retrieve candidates, score pairs, and assign each accepted record to at most one reference business.

## Results

The final v11 submission recorded **0.988936 macro F0.5 on the public leaderboard**. The figures below come from the original submission report.

| Measure | Recorded result | Evaluation scope |
| --- | ---: | --- |
| Macro F0.5 | **0.988936** | Public leaderboard, final v11 |
| Macro F0.5 | 0.988731 | Public leaderboard, v10 before French adaptation |
| Macro F0.5 | 0.99097 | Five-fold out-of-fold validation on US and India with a test-like distractor rate |
| Candidate retrieval recall | 98.97% US · 98.46% India | Labeled true pairs reaching the matcher |

French language adaptation improved the public leaderboard score by **0.000205** over v10. France had no training labels. The validation score covers the US and India.

## Architecture

![Six-stage SuperNova architecture with a French language adaptation branch](docs/architecture.svg)

1. **Normalize business records.** Standardize Unicode, business suffixes, web identifiers, and address components. Learn transliteration and address aliases from labeled training pairs. A second pass induces additional address aliases from high-confidence unlabeled matches.
2. **Retrieve candidates and build pair features.** A country-specific inverted index with 12 hashed key families retrieves the top 12 Source 1 candidates per Source 2 or Source 3 record. Pair features capture textual similarity, address agreement, number offsets, and retrieval context.
3. **Score pairs with LightGBM.** Five cross-fitted models generate out-of-fold training scores and averaged test scores.
4. **Rescore hard pairs with XLM-RoBERTa.** Five multilingual cross-encoders score ambiguous and contested candidates. Two French-adapted cross-encoders replace the French test scores. Their backbone is adapted through masked language modeling on unlabeled challenge text.
5. **Rank competing matches.** A second LightGBM model combines first-stage scores, cross-encoder scores, and features such as rival probability and rank.
6. **Write the submission.** Apply the decision threshold of 0.70 and enforce one Source 1 assignment per Source 2 or Source 3 record. Export `matching_results.tsv` and `candidate_pairs.tsv`.

The pipeline uses [Python](https://www.python.org/), [Polars](https://pola.rs/), [LightGBM](https://github.com/lightgbm-org/LightGBM), [PyTorch](https://pytorch.org/), and [Hugging Face Transformers](https://huggingface.co/docs/transformers/).

## Reproduce the pipeline

The original environment used Python 3.12.4 on Linux x86-64. CPU stages used 16 or more cores and about 180 GB RAM. The GPU stages ran on two A100 80 GB GPUs. The submission documentation specifies one or two GPUs with at least 40 GB each and about 150 GB of scratch space.

Use the challenge dataset supplied to participants. Its `dataset/` directory contains `train/` and `test/`. Stage 1 derives the transliteration dictionary and fold split locally when precomputed copies are unavailable.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.txt

export BER_DATA_DIR=/path/to/student_resource/dataset
export RUN_DIR=/path/to/scratch/supernova
export HF_DIR=/path/to/local/checkpoints

hf download FacebookAI/xlm-roberta-large --local-dir "$HF_DIR/xlm-roberta-large"
hf download FacebookAI/xlm-roberta-base --local-dir "$HF_DIR/xlm-roberta-base"

bash run_pipeline.sh
```

The large checkpoint is used for training and inference. The base checkpoint provides the tokenizer for preprocessing. To resume from existing intermediate files, pass a stage list such as `STAGES="5 6" bash run_pipeline.sh`. The runner writes both submission files to `$RUN_DIR/out_v11/`. The seed is 2026. BF16 GPU runs can differ slightly across hardware.

## Repository map

| Path | Purpose |
| --- | --- |
| [`src/`](src/) | Data preparation, retrieval, model training, scoring, and submission writing |
| [`run_pipeline.sh`](run_pipeline.sh) | Original six-stage orchestration with local generation of training-derived inputs |
| [`requirements.txt`](requirements.txt) | Dependency versions from the final submission |
| [`docs/architecture.svg`](docs/architecture.svg) | Architecture with numbered data flow and technology logos |

Challenge data, generated predictions, model weights, intermediate files, and machine-specific HPC job files are kept outside the repository.
