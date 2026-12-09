# Efficient Uncertainty Quantification in Earth Observation via Diversity-Enforced Decoder Ensembles and Knowledge Distillation

Shared Clay encoder with M diverse decoder heads, distilled into a single Dirichlet (EnDD) student,
for semantic segmentation of Earth observation imagery (FBP, reBEN Sentinel-2, reBEN Sentinel-1).

## Layout

    configs/      paths, class lists, dataset metadata
    models/       encoder, decoder ensemble, student, InferredDecoder (rebuilds an ensemble from a checkpoint)
    utils/        datasets, training loop, metrics, visualisation, FLOPs profiling
    training/     extract_embeddings, train_decoders (FBP), train_e2e_reben, train_e2e_reben_sar
    evaluation/   reeval_auroc, calibration, linear mode connectivity, inference cost, visualisations

## Setup

    conda env create -f environment.yml
    conda activate thesis_env

Optionally set `OUT_DIR` to choose where checkpoints, logs and metrics are written (defaults to the repository root).

## Running

Run everything as a module from the repository root:

    python -m training.train_e2e_reben --help
    python -m evaluation.reeval_auroc --help

FBP uses a frozen encoder: run `training.extract_embeddings` first, then `training.train_decoders`.
reBEN and SAR fine-tune the encoder end to end (`training.train_e2e_reben`, `training.train_e2e_reben_sar`).
Pass `--train_student` to train the student alongside the ensemble.
