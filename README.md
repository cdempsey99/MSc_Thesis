# Efficient Uncertainty Quantification in Earth Observation via Diversity-Enforced Decoder Ensembles and Knowledge Distillation

A shared Clay encoder feeds M diverse decoder heads, which are then distilled into a single Dirichlet (EnDD) student
for semantic segmentation of Earth observation imagery (FBP, reBEN Sentinel-2 and reBEN Sentinel-1).

## Layout

    configs/      paths, class lists, dataset metadata
    models/       encoder, decoder ensemble, student, InferredDecoder (rebuilds an ensemble from a checkpoint)
    utils/        datasets, training loop, metrics, visualisation, FLOPs profiling
    training/     extract_embeddings, train_decoders (FBP), train_e2e_reben, train_e2e_reben_sar
    evaluation/   reeval_auroc, calibration, linear mode connectivity, inference cost, visualisations

## Setup

    conda env create -f environment.yml
    conda activate thesis_env

You can optionally set `OUT_DIR` to control where checkpoints, logs and metrics are saved (the default is the repository root).

## Running

All scripts are run as modules from the repository root:

    python -m training.train_e2e_reben --help
    python -m evaluation.reeval_auroc --help

FBP keeps the encoder frozen, so run `training.extract_embeddings` first and then `training.train_decoders`.
For reBEN and SAR the encoder is fine-tuned end to end (`training.train_e2e_reben`, `training.train_e2e_reben_sar`).
Add `--train_student` to train the student together with the ensemble.
