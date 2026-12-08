import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from configs.config import *
from torch.utils.data import DataLoader
from pathlib import Path
import json
import time
import argparse
import random
import numpy as np
import os
import gc
import matplotlib.pyplot as plt
import rasterio
from rasterio.windows import Window
import math
from scipy.stats import spearmanr

from utils.misc import (log_msg, save_checkpoint, FocalLoss, js_divergence_loss, pearson_diversity_loss,
                        orthogonality_loss, endd_loss, get_temperature, resume_student_cosine, evaluate_error_localization,
                        ensemble_uncertainty_and_pred, dirichlet_uncertainty_and_pred,
                        _select_visualization_patches, auroc_pixels_per_batch, auroc_pixel_sample,
                        HeadLossTracker)
from utils.dataset_e2e import load_reben_splits, ReBENRawDataset
S2_WAVES = ReBENRawDataset.WAVELENGTHS  # [0.6646, 0.5598, 0.4924] μm — S2 B04/B03/B02
from utils.visualisation import (plot_loss_curves, visualise_all_metrics, plot_confusion_matrix,
                                 plot_reliability_diagram, visualise_student_uncertainty)
from models.ensemble import DecoderEnsemble, StudentHead, VariationalBottleneck, VBEvalWrapper
from models.encoder import (
    initialize_clay_encoder_partial_unfreeze,
    get_encoder_representation_partial,
    REBEN_GSD,
)
from utils.misc import get_decoder_output_maps
from utils.training import _ensemble_forward
from utils.profile_flops import ensure_flops_profile, start_compute_tracking, record_compute_cost

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _WithIndex(torch.utils.data.Dataset):
    """Wraps a dataset so each item also returns its index - needed by --head_mask_mode fixed to
    look up a patch's permanent head assignment. Module-level so DataLoader workers can pickle it."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, mask = self.ds[i]
        return img, mask, i


def _bn_snapshot(module):
    """Per-channel running_mean/running_var for every BatchNorm2d in module — cheap to clone every batch."""
    return {name: (m.running_mean.clone(), m.running_var.clone())
            for name, m in module.named_modules() if isinstance(m, nn.BatchNorm2d)}


def _bn_restore(module, snapshot):
    """Undo a forward pass's BatchNorm running-stat update after a non-finite loss.

    GradScaler already prevents a bad batch from corrupting weights (it skips the optimizer
    step on overflow), but running_mean/running_var update unconditionally on every forward
    call in train mode — a single non-finite activation can permanently poison them, and since
    every later batch (train or eval) then reads that buffer, the corruption never self-recovers.
    This is the only persistent state a single bad batch can leave behind, so restoring it here
    (and skipping this batch's backward/optimizer step entirely) fully undoes the batch's effect.
    """
    for name, m in module.named_modules():
        if isinstance(m, nn.BatchNorm2d) and name in snapshot:
            mean, var = snapshot[name]
            m.running_mean.copy_(mean)
            m.running_var.copy_(var)


def train_e2e_reben(args):
    run_name = f"{args.run_name}_{time.strftime('%Y%m%d_%H%M')}"
    log_msg(f"Run name: {run_name}")
    log_msg(f"Running reBEN E2E training with inputs:\n {vars(args)}")

    # 1. Data — official splits from metadata.parquet
    train_ds, val_ds, test_ds = load_reben_splits(
        metadata_path=args.metadata_path,
        s2_root=args.s2_root,
        ref_root=args.ref_root,
        exclude_snow=not args.include_snow,
        exclude_cloud=not args.include_cloud,
        max_patches=args.max_patches,
        max_val_patches=args.max_val_patches,
        exclude_countries=getattr(args, "exclude_countries", None),
        clay_normalise=args.clay_normalise_s2,
    )

    # persistent_workers avoids respawning num_workers processes at the start of every epoch -
    # only valid when num_workers > 0, so guarded rather than a bare True.
    persistent = args.num_workers > 0
    # Training loader also yields each patch's dataset index, used by --head_mask_mode fixed to
    # give every patch a permanent head assignment. Val/test loaders are untouched.
    train_loader = DataLoader(_WithIndex(train_ds), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=persistent)

    # Per-head sample masks (Bootstrapped-DQN-style, Osband et al. 2016): each head's task loss only
    # counts the patches its mask selects, so heads learn from different subsets despite sharing one
    # encoder pass. p=1 (default) = every head trains on every patch, i.e. the original behaviour.
    use_head_masks = args.head_mask_prob < 1.0
    fixed_head_masks = None
    if use_head_masks:
        if args.head_mask_mode == "fixed":
            g = torch.Generator().manual_seed(args.head_mask_seed)
            fixed_head_masks = (torch.rand(len(train_ds), args.ensemble_size, generator=g)
                                < args.head_mask_prob).to(DEVICE)  # [N, M], drawn once for the whole run
        log_msg(f"Per-head sample masking: p={args.head_mask_prob}, mode={args.head_mask_mode} "
                f"(each head trains on ~{args.head_mask_prob * args.batch_size:.0f} of {args.batch_size} patches per batch)")
    if args.no_mean_logit_loss:
        log_msg("Ensemble-mean (averaged-logit) task loss term disabled: per-head losses only")
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=persistent)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=persistent)

    # 2. Models
    log_msg(f"Initialising encoder with {args.n_unfrozen_blocks} unfrozen blocks...")
    encoder_model = initialize_clay_encoder_partial_unfreeze(
        n_unfrozen_blocks=args.n_unfrozen_blocks, single_norm=args.clay_single_norm,
        native_forward=args.clay_native_forward, gsd=REBEN_GSD
    )

    log_msg("Initialising decoder ensemble...")
    decoder = DecoderEnsemble(
        M=args.ensemble_size,
        in_channels=1024,
        embed_dim=args.decoder_embed_dim,
        num_classes=args.num_classes,
        architecture_variation=args.architecture_variation,
    )
    decoder.to(DEVICE)
    head_tracker = HeadLossTracker(decoder.M, DEVICE)  # per-head train/val losses + ensemble val NLL
    if args.architecture_variation:
        log_msg(f"Per-head architecture variation enabled - refine_blocks: {decoder.refine_block_counts}, embed_dim: {decoder.head_embed_dims}")

    bottleneck = None
    if args.use_variational_bottleneck:
        bottleneck = VariationalBottleneck(channels=1024, num_heads=args.ensemble_size, sigma_prior=args.sigma_prior)
        bottleneck.to(DEVICE)
        log_msg(f"VariationalBottleneck enabled (sigma_prior={args.sigma_prior}, lam_kl={args.lam_kl})")
    eval_model = VBEvalWrapper(decoder, bottleneck) if bottleneck is not None else decoder

    student_model = None
    student_optimizer = None
    student_scheduler = None
    student_scaler = None
    if args.train_student:
        student_model = StudentHead(in_channels=1024, embed_dim=args.decoder_embed_dim, num_classes=args.num_classes)
        student_model.to(DEVICE)
        student_optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.lr_decoder, weight_decay=0.05, fused=True)
        student_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            student_optimizer, T_max=args.num_epochs, eta_min=1e-6
        )
        student_base_lrs = list(student_scheduler.base_lrs)  # captured before any checkpoint load overwrites lr
        student_scaler = torch.cuda.amp.GradScaler()
        log_msg("StudentHead instantiated for parallel AS4 training")

    flops_profile = ensure_flops_profile(
        config={
            "dataset": "reben",
            "encoder_type": "finetuned",
            "n_unfrozen_blocks": args.n_unfrozen_blocks,
            "ensemble_size": args.ensemble_size,
            "decoder_embed_dim": args.decoder_embed_dim,
            "num_classes": args.num_classes,
            "architecture_variation": args.architecture_variation,
            "in_channels": 3,
            "batch_size": args.batch_size,
            "include_student": args.train_student,
            "diversity_methods": args.diversity_methods,
        },
        decoder=decoder,
        student=student_model,
        encoder=encoder_model,
        waves=S2_WAVES,
    )

    # 3. Optimiser with differential LRs
    trainable_enc = [p for p in encoder_model.parameters() if p.requires_grad]
    optimizer_param_groups = [
        {'params': trainable_enc,         'lr': args.lr_encoder, 'weight_decay': 0.01},
        {'params': decoder.parameters(),  'lr': args.lr_decoder, 'weight_decay': 0.05},
    ]
    if bottleneck is not None:
        optimizer_param_groups.append({'params': bottleneck.parameters(), 'lr': args.lr_decoder, 'weight_decay': 0.05})
    # fused=True runs the whole AdamW update as a few multi-tensor CUDA kernels instead of a
    # loop of small per-parameter kernels (profiled ~4.8ms/step on the unfused version).
    optimizer = torch.optim.AdamW(optimizer_param_groups, fused=True)

    def warmup_lambda(epoch):
        return min(1.0, float(epoch + 1) / float(max(1, args.warmup_epochs)))

    # --lr_schedule cosine: same linear warmup, then cosine decay from the base lr (reached on the
    # last warmup epoch) to lr_min_ratio * base on the final epoch. Every run follows the identical
    # lr path, unlike plateau halving, which fired at different epochs (or never) between repeats of
    # the same config and was the main confounder in the 01-02/10 noise runs. lambda(k) is the lr
    # factor for 0-indexed epoch k, matching warmup_lambda's convention.
    # Extensions: 'end' is the original planned length, saved in the last checkpoint. Resuming at or
    # past it with a larger --num_epochs sets 'restart' to the resume epoch: a deliberate SGDR warm
    # restart (base lr, then a fresh cosine to the floor over the added epochs), as FBP's
    # _restart_cosine and the student's resume_student_cosine already do. Without this the curve
    # would be redrawn over the new length and the lr would jump to wherever it landed mid-curve.
    cosine_state = {'end': args.num_epochs, 'restart': None}

    def _cosine(t):
        return args.lr_min_ratio + (1.0 - args.lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    def cosine_lambda(epoch):
        if cosine_state['restart'] is not None and epoch >= cosine_state['restart']:
            restart = cosine_state['restart']
            return _cosine((epoch - restart) / max(1, args.num_epochs - 1 - restart))
        if epoch < args.warmup_epochs - 1:
            return warmup_lambda(epoch)
        return _cosine((epoch - (args.warmup_epochs - 1)) / max(1, cosine_state['end'] - args.warmup_epochs))

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_lambda if args.lr_schedule == "cosine" else warmup_lambda)
    plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-8
    )
    log_msg(f"LR schedule: {args.lr_schedule} ({args.warmup_epochs} warmup epochs"
            + (f", cosine to {args.lr_min_ratio}x base by epoch {args.num_epochs})" if args.lr_schedule == "cosine"
               else ", then halve on 5-epoch val plateau)"))
    scaler = torch.cuda.amp.GradScaler()

    if args.use_focal_loss:
        criterion = FocalLoss(gamma=args.focal_gamma, ignore_index=0)
        log_msg(f"Using Focal Loss (gamma={args.focal_gamma})")
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=0)
        log_msg("Using CrossEntropyLoss")

    runs_dir = os.path.join(os.getenv("OUT_DIR", "results"), "runs")
    os.makedirs(runs_dir, exist_ok=True)

    # 4. Resume logic
    start_epoch = 0
    loss_history = {"train": [], "val": []}
    best_val_loss = float('inf')
    best_student_val_loss = float('inf')

    if args.resume:
        resume_ckpt_epochs = {}
        saved_lr_plan = None
        decoder_ckpt = Path(args.resume_decoder_path) if args.resume_decoder_path else None
        encoder_ckpt = Path(args.resume_encoder_path) if args.resume_encoder_path else None
        if decoder_ckpt and decoder_ckpt.exists():
            log_msg(f"Resuming decoder from {decoder_ckpt}...")
            ckpt = torch.load(decoder_ckpt, map_location=DEVICE)
            decoder.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            # load_state_dict copies the saved param_group settings wholesale, including
            # fused=None from pre-fused checkpoints - re-enable it so resumed runs keep the speedup.
            for g in optimizer.param_groups:
                g['fused'] = True
            best_val_loss = ckpt.get('best_val_loss', float('inf'))
            resume_ckpt_epochs['decoder'] = ckpt.get('epoch')
            # ReduceLROnPlateau's memory (best val loss, epochs without improvement) and the AMP
            # GradScaler's scale - both previously reset on resume. Missing in older checkpoints.
            if ckpt.get('plateau_scheduler_state_dict') is not None:
                plateau_scheduler.load_state_dict(ckpt['plateau_scheduler_state_dict'])
            if ckpt.get('scaler_state_dict') is not None:
                scaler.load_state_dict(ckpt['scaler_state_dict'])
            if ckpt.get('lr_schedule') == "cosine":
                saved_lr_plan = (ckpt.get('lr_schedule_num_epochs'), ckpt.get('lr_schedule_restart_epoch'))
            if bottleneck is not None:
                if ckpt.get('bottleneck_state_dict') is not None:
                    bottleneck.load_state_dict(ckpt['bottleneck_state_dict'])
                    log_msg("Resumed VariationalBottleneck weights")
                else:
                    log_msg("WARNING: --use_variational_bottleneck set but checkpoint has no saved bottleneck state — bottleneck starting fresh")
        if encoder_ckpt and encoder_ckpt.exists():
            log_msg(f"Resuming encoder from {encoder_ckpt}...")
            enc_ckpt = torch.load(encoder_ckpt, map_location=DEVICE)
            resume_ckpt_epochs['encoder'] = enc_ckpt.get('epoch')
            encoder_model.load_state_dict(enc_ckpt['encoder_state_dict'], strict=False)
        if student_model is not None and args.resume_student_path:
            student_ckpt_path = Path(args.resume_student_path)
            if student_ckpt_path.exists():
                log_msg(f"Resuming student from {student_ckpt_path}...")
                student_ckpt = torch.load(student_ckpt_path, map_location=DEVICE)
                student_model.load_state_dict(student_ckpt['model_state_dict'])
                if 'optimizer_state_dict' in student_ckpt:
                    student_optimizer.load_state_dict(student_ckpt['optimizer_state_dict'])
                    for g in student_optimizer.param_groups:
                        g['fused'] = True
                best_student_val_loss = student_ckpt.get('best_student_val_loss', float('inf'))
                resume_ckpt_epochs['student'] = student_ckpt.get('epoch')
                if student_ckpt.get('scaler_state_dict') is not None:
                    student_scaler.load_state_dict(student_ckpt['scaler_state_dict'])
            else:
                log_msg(f"WARNING: --resume_student_path given but not found at {student_ckpt_path}, student starts fresh")
        start_epoch = args.resume_epoch
        # --resume_epoch is typed by hand; every checkpoint records the epoch it was saved at.
        # A mismatch means the wrong checkpoint (e.g. a 'best' instead of 'last', or another run's)
        # - stop before training on it. Skipped when resume_epoch >= num_epochs (reeval-only).
        if start_epoch < args.num_epochs:
            mismatched = {k: v for k, v in resume_ckpt_epochs.items() if v is not None and v != start_epoch}
            if mismatched:
                raise ValueError(f"--resume_epoch {start_epoch} does not match the checkpoint(s) being "
                                 f"resumed: {mismatched}. Check the resume paths / resume_epoch.")
        loss_path = os.path.join(runs_dir, f"{args.run_name}_loss_history.json")
        if os.path.exists(loss_path):
            with open(loss_path) as f:
                loss_history = json.load(f)
        log_msg(f"Resuming from epoch {start_epoch + 1}")
        if args.lr_schedule == "cosine" and start_epoch < args.num_epochs:
            if saved_lr_plan is None:
                raise ValueError("--lr_schedule cosine resume needs a last_decoder checkpoint saved by a cosine "
                                 "run; this one has no cosine schedule info (plateau run, or a 'best' checkpoint?)")
            saved_num_epochs, saved_restart = saved_lr_plan
            if saved_num_epochs == args.num_epochs:
                # Cut-off run, same plan: continue the original curve (including any earlier restart)
                cosine_state.update(end=saved_num_epochs, restart=saved_restart)
            elif args.num_epochs > saved_num_epochs and start_epoch >= saved_num_epochs:
                cosine_state.update(end=saved_num_epochs, restart=start_epoch)
                log_msg(f"Extension {saved_num_epochs} -> {args.num_epochs} epochs: cosine warm restart "
                        f"from base lr over epochs {start_epoch + 1}-{args.num_epochs}")
            else:
                raise ValueError(f"Cosine schedule was planned for {saved_num_epochs} epochs; resuming at epoch "
                                 f"{start_epoch} with --num_epochs {args.num_epochs} is ambiguous. Finish the "
                                 f"original {saved_num_epochs} epochs first, then extend from there.")
        # LambdaLR sets lr = base * lambda(step count) absolutely, so stepping start_epoch times
        # repositions it exactly. Cosine needs this for every epoch, plateau only inside warmup.
        if args.lr_schedule == "cosine" or start_epoch < args.warmup_epochs:
            for _ in range(start_epoch):
                warmup_scheduler.step()
        if student_scheduler is not None:
            student_scheduler = resume_student_cosine(student_optimizer, student_base_lrs, start_epoch,
                                                      args.num_epochs, args.original_num_epochs)
            log_msg(f"Student LR schedule positioned at epoch {start_epoch} "
                    f"(lr={student_optimizer.param_groups[0]['lr']:.2e})")

    if args.compile:
        # Wrap the actual invoked submodule (encoder_model.model.encoder.transformer), not
        # encoder_model itself - get_encoder_representation_partial calls the transformer
        # submodule directly, bypassing encoder_model's own forward(), so compiling the outer
        # wrapper would silently do nothing. Applied after resume so we compile the already-
        # loaded weights, not compile-then-load. Default mode only - reduce-overhead (CUDA
        # graphs) hangs when combined with torch.profiler and was never re-tested without it,
        # so not used here without further verification.
        # nn.Module.compile() compiles in place rather than returning a torch.compile wrapper -
        # the wrapper prefixes every state_dict key with "_orig_mod.", which made checkpoints from
        # compiled runs unloadable into uncompiled models (the encoder's strict=False load would
        # even skip the fine-tuned transformer weights silently).
        log_msg("Compiling encoder transformer and decoder (mode=default)...")
        encoder_model.model.encoder.transformer.compile()
        decoder.compile()

    # 5. Training loop
    log_msg("Starting training...")

    compute_start_epoch = start_epoch
    training_start_time = start_compute_tracking()

    # Built once rather than per batch - the trainable set doesn't change during training.
    clip_params = [p for p in encoder_model.parameters() if p.requires_grad] + list(decoder.parameters())
    if bottleneck is not None:
        clip_params += list(bottleneck.parameters())

    for epoch in range(start_epoch, args.num_epochs):
        log_msg(f"Starting epoch {epoch + 1}...")
        # Loss accumulators live on the GPU and are only .item()'d once per epoch - a per-batch
        # .item() forces a CPU-GPU sync that stops the CPU queueing the next batch's kernels early.
        epoch_task_loss = torch.zeros((), device=DEVICE)
        epoch_jsd_loss = torch.zeros((), device=DEVICE)
        epoch_pearson_loss = torch.zeros((), device=DEVICE)
        epoch_orth_loss = torch.zeros((), device=DEVICE)
        epoch_student_loss = torch.zeros((), device=DEVICE)
        n_valid_batches = 0
        n_skipped_batches = 0
        # Annealed over the ORIGINAL run's length and held at 1.0 for any extension epochs
        temp_end = args.original_num_epochs or args.num_epochs
        student_T = get_temperature(epoch - args.student_warmup_epochs, temp_end - args.student_warmup_epochs,
                                    args.student_T_start) \
            if (student_model is not None and epoch >= args.student_warmup_epochs) else None

        encoder_model.eval()
        transformer = encoder_model.model.encoder.transformer
        for block in transformer.layers[-args.n_unfrozen_blocks:]:
            block.train()
        transformer.norm.train()
        decoder.train()
        if bottleneck is not None:
            bottleneck.train()

        train_phase_start = time.perf_counter()
        for batch_imgs, batch_masks, batch_idx in train_loader:
            optimizer.zero_grad()
            # non_blocking lets the host->GPU copy overlap with compute (loaders use pin_memory=True)
            batch_imgs  = batch_imgs.to(DEVICE, non_blocking=True)
            batch_masks = batch_masks.to(DEVICE, non_blocking=True).long()

            bn_snapshot = _bn_snapshot(decoder)
            head_tracker.begin_batch()

            with torch.cuda.amp.autocast():
                features = get_encoder_representation_partial(batch_imgs, encoder_model, waves=S2_WAVES)
                all_preds, kl_loss, mean_std = _ensemble_forward(decoder, features, bottleneck)

                if use_head_masks:
                    if fixed_head_masks is not None:
                        head_masks = fixed_head_masks[batch_idx.to(DEVICE)].T  # [M, B]
                    else:
                        head_masks = torch.rand(decoder.M, batch_imgs.shape[0], device=DEVICE) < args.head_mask_prob
                total_task_loss = 0
                n_loss_terms = 0
                for head_idx in range(decoder.M):
                    if use_head_masks:
                        sel = head_masks[head_idx]
                        if not sel.any():  # vanishingly rare at p=0.5, batch 32: head simply skips this step
                            continue
                        head_loss = criterion(all_preds[head_idx][sel], batch_masks[sel])
                    else:
                        head_loss = criterion(all_preds[head_idx], batch_masks)
                    total_task_loss += head_loss
                    head_tracker.add_train(head_idx, head_loss)
                    n_loss_terms += 1
                if not args.no_mean_logit_loss:
                    mean_logits = all_preds.mean(dim=0)
                    total_task_loss += criterion(mean_logits, batch_masks)
                    n_loss_terms += 1
                task_loss = total_task_loss / max(n_loss_terms, 1)

            # Diversity losses computed in float32, outside autocast, for numerical stability
            div_loss_jsd = torch.tensor(0.0, device=DEVICE)
            div_loss_pearson = torch.tensor(0.0, device=DEVICE)
            div_loss_orth = torch.tensor(0.0, device=DEVICE)

            if "jsd" in args.diversity_methods:
                # No per-pair empty_cache here (see js_divergence_loss); launch scripts set
                # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to handle fragmentation instead.
                div_loss_jsd = js_divergence_loss(all_preds.float(), release_cache=False)
            if "pearson" in args.diversity_methods:
                div_loss_pearson = pearson_diversity_loss(all_preds.float())
            if "orthogonality" in args.diversity_methods:
                div_loss_orth = orthogonality_loss(decoder)

            total_loss = task_loss \
                + args.lam_jsd * div_loss_jsd \
                + args.lam_pearson * div_loss_pearson \
                + args.lam_orth * div_loss_orth \
                + args.lam_kl * kl_loss

            if not torch.isfinite(total_loss):
                _bn_restore(decoder, bn_snapshot)
                n_skipped_batches += 1
                log_msg(f"WARNING: non-finite loss at epoch {epoch+1} — task={task_loss.item():.4f}, "
                        f"jsd={div_loss_jsd.item():.4f}. Skipping this batch's backward/optimizer step "
                        f"and rolling back decoder BatchNorm running stats to their pre-batch snapshot "
                        f"(this is the only state a single bad batch can otherwise permanently corrupt).")
                continue

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            if student_model is not None and epoch >= args.student_warmup_epochs:
                student_optimizer.zero_grad()
                features_detached = features.detach()
                with torch.cuda.amp.autocast():
                    student_alphas = student_model(features_detached)
                d_loss = endd_loss(student_alphas.float(), all_preds.detach().float(), temperature=student_T)
                student_scaler.scale(d_loss).backward()
                student_scaler.unscale_(student_optimizer)
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
                student_scaler.step(student_optimizer)
                student_scaler.update()
                epoch_student_loss += d_loss.detach()

            epoch_task_loss += task_loss.detach()
            epoch_jsd_loss += div_loss_jsd.detach()
            epoch_pearson_loss += div_loss_pearson.detach()
            epoch_orth_loss += div_loss_orth.detach()
            n_valid_batches += 1
            head_tracker.commit_batch()  # only batches that actually stepped count towards the per-head means

        torch.cuda.synchronize()
        train_phase_time = time.perf_counter() - train_phase_start
        n_train_batches = n_valid_batches + n_skipped_batches
        log_msg(f"Train phase: {train_phase_time:.1f}s | {train_phase_time / max(n_train_batches, 1):.4f} s/batch | "
                f"{train_phase_time / max(n_train_batches * args.batch_size, 1):.4f} s/patch")

        avg_task = epoch_task_loss.item() / max(n_valid_batches, 1)
        avg_jsd = epoch_jsd_loss.item() / max(n_valid_batches, 1)
        avg_pearson = epoch_pearson_loss.item() / max(n_valid_batches, 1)
        avg_orth = epoch_orth_loss.item() / max(n_valid_batches, 1)
        epoch_student_loss = epoch_student_loss.item()

        loss_history["train"].append(avg_task)
        if "jsd" in args.diversity_methods:
            loss_history.setdefault("train_jsd", []).append(avg_jsd)
        if "pearson" in args.diversity_methods:
            loss_history.setdefault("train_pearson", []).append(avg_pearson)
        if "orthogonality" in args.diversity_methods:
            loss_history.setdefault("train_orth", []).append(avg_orth)
        if student_model is not None and epoch >= args.student_warmup_epochs:
            loss_history.setdefault("student_train", []).append(epoch_student_loss / max(n_valid_batches, 1))

        enc_lr = optimizer.param_groups[0]['lr']
        dec_lr = optimizer.param_groups[1]['lr']
        log_msg(f"Epoch [{epoch + 1}/{args.num_epochs}] - Task Loss: {avg_task:.4f} | JSD: {avg_jsd:.4f} | "
                f"Pearson: {avg_pearson:.4f} | Orth: {avg_orth:.4f} | "
                f"LR encoder: {enc_lr:.2e} decoder: {dec_lr:.2e}"
                + (f" | Skipped(non-finite): {n_skipped_batches}" if n_skipped_batches > 0 else ""))
        if student_model is not None and epoch >= args.student_warmup_epochs:
            log_msg(f"  Student EnDD train loss: {epoch_student_loss / len(train_loader):.4f} | T={student_T:.2f}")

        # Validation
        encoder_model.eval()
        decoder.eval()
        if bottleneck is not None:
            bottleneck.eval()
        if student_model is not None:
            student_model.eval()
        val_loss = 0
        student_val_loss = 0.0
        with torch.no_grad():
            for v_imgs, v_masks in val_loader:
                v_imgs  = v_imgs.to(DEVICE)
                v_masks = v_masks.to(DEVICE).long()
                with torch.cuda.amp.autocast():
                    features = get_encoder_representation_partial(v_imgs, encoder_model, waves=S2_WAVES)
                    all_preds = eval_model(features)
                    total_val_loss = 0
                    val_head_losses = []
                    for head_idx in range(decoder.M):
                        val_head_losses.append(criterion(all_preds[head_idx], v_masks))
                        total_val_loss += val_head_losses[-1]
                    mean_logits = all_preds.mean(dim=0)
                    total_val_loss += criterion(mean_logits, v_masks)
                    v_loss = total_val_loss / (decoder.M + 1)
                head_tracker.add_val(val_head_losses, all_preds, v_masks)
                val_loss += v_loss.item()

                if student_model is not None and epoch >= args.student_warmup_epochs:
                    with torch.cuda.amp.autocast():
                        student_alphas = student_model(features)
                    student_val_loss += endd_loss(student_alphas.float(), all_preds.float(),
                                                  temperature=student_T).item()

        avg_val_loss = val_loss / len(val_loader)
        loss_history["val"].append(avg_val_loss)
        log_msg(f"Validation Loss: {avg_val_loss:.8f}")
        head_tracker.log_epoch(loss_history)  # train_heads / val_heads / val_heads_nll / val_ensemble_nll

        # Stepped here, before any checkpoint is written, so a saved checkpoint always carries the
        # lr for the NEXT epoch - previously a plateau halving on a save epoch (every 5th) was
        # written after the save and silently lost on resume. Same between-epoch timing as before.
        if args.lr_schedule == "cosine" or epoch < args.warmup_epochs:
            warmup_scheduler.step()
        else:
            plateau_scheduler.step(avg_val_loss)
        if student_scheduler is not None:
            student_scheduler.step()

        if student_model is not None and epoch >= args.student_warmup_epochs:
            avg_student_val = student_val_loss / len(val_loader)
            loss_history.setdefault("student_val", []).append(avg_student_val)
            log_msg(f"  Student Val Loss: {avg_student_val:.6f}")
            if avg_student_val < best_student_val_loss:
                best_student_val_loss = avg_student_val
                save_checkpoint({'epoch': epoch + 1, 'model_state_dict': student_model.state_dict(),
                                 'optimizer_state_dict': student_optimizer.state_dict()},
                                str(CHECKPOINT_DIR), filename=f"{run_name}_best_student.pth")
                log_msg(f"  New best student val loss {best_student_val_loss:.6f} — saved")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_checkpoint({'epoch': epoch + 1, 'model_state_dict': decoder.state_dict(),
                             'optimizer_state_dict': optimizer.state_dict(),
                             'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None},
                            str(CHECKPOINT_DIR), filename=f"{run_name}_best_decoder.pth")
            save_checkpoint({'epoch': epoch + 1, 'encoder_state_dict': encoder_model.state_dict()},
                            str(CHECKPOINT_DIR), filename=f"{run_name}_best_encoder.pth")
            log_msg(f"New best val loss {best_val_loss:.6f} — saved")

        if (epoch + 1) % 5 == 0:
            save_checkpoint({'epoch': epoch + 1, 'model_state_dict': decoder.state_dict(),
                             'optimizer_state_dict': optimizer.state_dict(),
                             'best_val_loss': best_val_loss,
                             'plateau_scheduler_state_dict': plateau_scheduler.state_dict(),
                             'lr_schedule': args.lr_schedule,
                             'lr_schedule_num_epochs': args.num_epochs,
                             'lr_schedule_restart_epoch': cosine_state['restart'],
                             'scaler_state_dict': scaler.state_dict(),
                             'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None},
                            str(CHECKPOINT_DIR), filename=f"{run_name}_last_decoder.pth")
            save_checkpoint({'epoch': epoch + 1, 'encoder_state_dict': encoder_model.state_dict()},
                            str(CHECKPOINT_DIR), filename=f"{run_name}_last_encoder.pth")
            if student_model is not None:
                save_checkpoint({'epoch': epoch + 1, 'model_state_dict': student_model.state_dict(),
                                 'optimizer_state_dict': student_optimizer.state_dict(),
                                 'best_student_val_loss': best_student_val_loss,
                                 'scaler_state_dict': student_scaler.state_dict()},
                                str(CHECKPOINT_DIR), filename=f"{run_name}_last_student.pth")
            loss_path = os.path.join(runs_dir, f"{run_name}_loss_history.json")
            with open(loss_path, "w") as f:
                json.dump(loss_history, f, indent=2)

        # --snapshot_epochs: permanent copies of the weights at the listed epochs (never overwritten), named so
        # reeval_auroc.py can score them with the stem <run_name>_ep<N>. Weights only, no optimizer state.
        if args.snapshot_epochs and (epoch + 1) in args.snapshot_epochs:
            snap = f"{run_name}_ep{epoch + 1}"
            save_checkpoint({'epoch': epoch + 1, 'model_state_dict': decoder.state_dict(),
                             'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None},
                            str(CHECKPOINT_DIR), filename=f"{snap}_decoder.pth")
            save_checkpoint({'epoch': epoch + 1, 'encoder_state_dict': encoder_model.state_dict()},
                            str(CHECKPOINT_DIR), filename=f"{snap}_encoder.pth")
            if student_model is not None:
                save_checkpoint({'epoch': epoch + 1, 'model_state_dict': student_model.state_dict()},
                                str(CHECKPOINT_DIR), filename=f"{snap}_student.pth")
            log_msg(f"Snapshot saved: {snap}_*.pth")


    record_compute_cost(flops_profile, epochs_completed=args.num_epochs - compute_start_epoch,
                        batches_per_epoch=len(train_loader), start_time=training_start_time,
                        run_name=run_name)

    # Final save
    timestamp = time.strftime("%Y%m%d_%H%M")
    save_checkpoint({'epoch': args.num_epochs, 'model_state_dict': decoder.state_dict(),
                     'optimizer_state_dict': optimizer.state_dict(),
                     'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None},
                    str(CHECKPOINT_DIR), filename=f"{run_name}_final_decoder_{timestamp}.pth")
    save_checkpoint({'epoch': args.num_epochs, 'encoder_state_dict': encoder_model.state_dict()},
                    str(CHECKPOINT_DIR), filename=f"{run_name}_final_encoder_{timestamp}.pth")
    if student_model is not None:
        save_checkpoint({'epoch': args.num_epochs, 'model_state_dict': student_model.state_dict(),
                         'optimizer_state_dict': student_optimizer.state_dict()},
                        str(CHECKPOINT_DIR), filename=f"{run_name}_final_student_{timestamp}.pth")
    loss_path = os.path.join(runs_dir, f"{run_name}_loss_history.json")
    with open(loss_path, "w") as f:
        json.dump(loss_history, f, indent=2)
    log_msg("Training completed.")
    plot_loss_curves(loss_path, save_name=f"{run_name}_loss_curves")

    # Load best for evaluation (--eval_checkpoint final keeps the final-epoch weights instead)
    best_decoder_path = CHECKPOINT_DIR / f"{run_name}_best_decoder.pth"
    if args.eval_checkpoint == "final":
        log_msg("--eval_checkpoint=final: evaluating final-epoch weights (teacher and student), "
                "not the val-loss best checkpoints")
    elif best_decoder_path.exists():
        ckpt = torch.load(best_decoder_path, map_location=DEVICE)
        decoder.load_state_dict(ckpt['model_state_dict'])
        if bottleneck is not None and ckpt.get('bottleneck_state_dict') is not None:
            bottleneck.load_state_dict(ckpt['bottleneck_state_dict'])
    best_encoder_path = CHECKPOINT_DIR / f"{run_name}_best_encoder.pth"
    if args.eval_checkpoint != "final" and best_encoder_path.exists():
        enc_ckpt = torch.load(best_encoder_path, map_location=DEVICE)
        encoder_model.load_state_dict(enc_ckpt['encoder_state_dict'], strict=False)
    if student_model is not None and args.eval_checkpoint != "final":
        best_student_path = CHECKPOINT_DIR / f"{run_name}_best_student.pth"
        if best_student_path.exists():
            student_ckpt = torch.load(best_student_path, map_location=DEVICE)
            student_model.load_state_dict(student_ckpt['model_state_dict'])

    log_msg("Running evaluation...")
    evaluate_test_set_reben(encoder_model, eval_model, test_loader, args, run_name=f"{run_name}_teacher")
    if student_model is not None:
        evaluate_student_test_set_reben(encoder_model, student_model, test_loader, args, run_name=f"{run_name}_student")
        evaluate_uncertainty_correlation_reben(encoder_model, eval_model, student_model, test_loader, args,
                                              run_name=f"{run_name}_student")

    def _teacher_forward(imgs):
        with torch.cuda.amp.autocast():
            features = get_encoder_representation_partial(imgs, encoder_model, waves=S2_WAVES)
            return eval_model(features)

    evaluate_error_localization(
        lambda imgs: ensemble_uncertainty_and_pred(_teacher_forward(imgs), args.num_classes),
        test_loader, args, run_name=run_name, who="teacher"
    )

    if student_model is not None:
        def _student_forward(imgs):
            with torch.cuda.amp.autocast():
                features = get_encoder_representation_partial(imgs, encoder_model, waves=S2_WAVES)
                return student_model(features)

        evaluate_error_localization(
            lambda imgs: dirichlet_uncertainty_and_pred(_student_forward(imgs).float()),
            test_loader, args, run_name=run_name, who="student"
        )

    return decoder, encoder_model, student_model


def evaluate_test_set_reben(encoder_model, decoder, test_loader, args, run_name):
    encoder_model.eval()
    decoder.eval()

    num_classes = args.num_classes
    class_names = REBEN_CLASSES
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    num_bins = 10
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_conf_sums  = np.zeros(num_bins)
    bin_acc_sums   = np.zeros(num_bins, dtype=np.int64)
    bin_counts     = np.zeros(num_bins, dtype=np.int64)
    patch_count = 0
    nll_sum = 0.0
    nll_count = 0
    auroc_entropy = []
    auroc_errors  = []
    auroc_epistemic = []  # same pixels as auroc_entropy: does head disagreement (MI) rank the errors?
    auroc_aleatoric = []  # ... and the mean per-head entropy, for comparison
    # Seeded uniform pixel sample from every batch (see utils.misc.auroc_pixel_sample) - was first 2M pixels
    auroc_per_batch = auroc_pixels_per_batch(test_loader)
    auroc_gen = torch.Generator().manual_seed(0)
    n_pairs = decoder.M * (decoder.M - 1) // 2
    head_conf_matrices = [np.zeros((num_classes, num_classes), dtype=np.int64) for _ in range(decoder.M)]
    # Decision-level diversity counts over all labelled pixels, kept on GPU until the end:
    # pairwise disagreements, pairwise double-faults (both heads wrong), per-head errors,
    # ensemble errors, and pixels where at least one head is right (oracle).
    div_pixels = 0
    pair_disagree = torch.zeros(decoder.M, decoder.M, device=DEVICE)
    pair_double_fault = torch.zeros(decoder.M, decoder.M, device=DEVICE)
    head_errors = torch.zeros(decoder.M, device=DEVICE)
    ens_errors = torch.zeros((), device=DEVICE)
    oracle_correct = torch.zeros((), device=DEVICE)
    total_ent_sum = 0.0
    aleatoric_sum = 0.0
    jsd_sum = 0.0
    uq_count = 0

    # 3 GLOBAL indices for the qualitative teacher figure — at least 90% labelled,
    # fresh random draw each run (see _select_visualization_patches docstring)
    vis_global_indices = set(_select_visualization_patches(test_loader.dataset, num_vis=6, max_unlabelled_frac=0.10))
    vis_count = 0

    with torch.no_grad():
        for batch_idx, (test_imgs, test_masks) in enumerate(test_loader):
            test_imgs = test_imgs.to(DEVICE)

            with torch.cuda.amp.autocast():
                features  = get_encoder_representation_partial(test_imgs, encoder_model, waves=S2_WAVES)
                all_preds = decoder(features)

            all_head_probs_f32 = torch.stack([torch.softmax(all_preds[m].float(), dim=1)
                                              for m in range(decoder.M)])  # [M, B, C, H, W]
            mean_probs_f32 = all_head_probs_f32.mean(dim=0)  # true probability mixture: mean(softmax), not softmax(mean)
            class_maps  = torch.argmax(mean_probs_f32, dim=1).cpu().numpy()
            conf_maps   = torch.max(mean_probs_f32, dim=1)[0].cpu().numpy()
            test_masks_t   = test_masks.to(DEVICE).long()
            labelled_t     = test_masks_t > 0
            if labelled_t.any():
                log_probs = torch.log(mean_probs_f32.clamp(min=1e-10))
                gt_idx    = test_masks_t.unsqueeze(1).clamp(0, num_classes - 1)
                nll_sum  += (-log_probs.gather(1, gt_idx).squeeze(1)[labelled_t]).sum().item()
                nll_count += labelled_t.sum().item()
                ent_t = -(mean_probs_f32 * torch.log(mean_probs_f32.clamp(min=1e-10))).sum(dim=1)
                auroc_t = auroc_pixel_sample(labelled_t, auroc_per_batch, auroc_gen)
                ens_wrong_t = torch.argmax(mean_probs_f32, dim=1) != test_masks_t
                auroc_entropy.append(ent_t[auroc_t].cpu().numpy())
                auroc_errors.append(ens_wrong_t.float()[auroc_t].cpu().numpy())
                # UQ decomposition
                total_ent_sum += ent_t[labelled_t].sum().item()
                aleat = torch.zeros_like(ent_t)
                for m in range(decoder.M):
                    hp = all_head_probs_f32[m]
                    aleat += -(hp * torch.log(hp.clamp(1e-10))).sum(dim=1)
                aleat /= decoder.M
                aleatoric_sum += aleat[labelled_t].sum().item()
                uq_count += labelled_t.sum().item()
                if decoder.M > 1:
                    auroc_aleatoric.append(aleat[auroc_t].cpu().numpy())
                    auroc_epistemic.append((ent_t - aleat).clamp(min=0)[auroc_t].cpu().numpy())
                if decoder.M > 1:
                    gt_l = test_masks_t[labelled_t]                                     # [P]
                    head_pred_l = torch.argmax(all_head_probs_f32, dim=2)[:, labelled_t]  # [M, P]
                    head_wrong_l = head_pred_l != gt_l                                  # [M, P]
                    div_pixels += gt_l.numel()
                    head_errors += head_wrong_l.sum(dim=1)
                    ens_errors += ens_wrong_t[labelled_t].sum()
                    oracle_correct += (~head_wrong_l).any(dim=0).sum()
                    for i in range(decoder.M):
                        for j in range(i + 1, decoder.M):
                            pair_disagree[i, j] += (head_pred_l[i] != head_pred_l[j]).sum()
                            pair_double_fault[i, j] += (head_wrong_l[i] & head_wrong_l[j]).sum()
                if n_pairs > 0:
                    for i in range(decoder.M):
                        for j in range(i + 1, decoder.M):
                            p, q = all_head_probs_f32[i], all_head_probs_f32[j]
                            m_pq = 0.5 * (p + q)
                            jsd = (-(m_pq * torch.log(m_pq.clamp(1e-10))).sum(dim=1)
                                   + 0.5 * (p * torch.log(p.clamp(1e-10))).sum(dim=1)
                                   + 0.5 * (q * torch.log(q.clamp(1e-10))).sum(dim=1))
                            jsd_sum += jsd[labelled_t].sum().item()

            head_preds_np = torch.argmax(all_head_probs_f32, dim=2).cpu().numpy()  # [M, B, H, W]
            for b in range(test_imgs.shape[0]):
                gt = test_masks[b].squeeze().cpu().numpy()

                if vis_count < 3:
                    g_idx = batch_idx * test_loader.batch_size + b
                    if g_idx in vis_global_indices:
                        # features came out of autocast (fp16) — decoder itself isn't run under
                        # autocast here, so cast back to fp32 before feeding get_decoder_output_maps
                        single_feat = features[b].unsqueeze(0).float()
                        _, class_map_vis, var_map, ent_map, mi_map = get_decoder_output_maps(
                            decoder, single_feat, save_name=f"{run_name}_patch_{g_idx}"
                        )
                        # test_imgs is already the raw (reflectance-scaled) model input for this
                        # patch — no separate raw-file reload needed, unlike FBP's pre-baked-
                        # embeddings pipeline where the raw image isn't otherwise available here
                        raw_img = test_imgs[b].cpu().numpy()
                        raw_patch = (raw_img - raw_img.min()) / (raw_img.max() - raw_img.min() + 1e-10)
                        raw_patch = np.transpose(raw_patch, (1, 2, 0))

                        patch_dir, _, _ = test_loader.dataset.get_patch_info(g_idx)
                        patch_id = Path(patch_dir).name

                        visualise_all_metrics(
                            class_map=class_map_vis,
                            variance_map=var_map,
                            total_entropy=ent_map,
                            mi_map=mi_map,
                            ground_truth=gt,
                            hide_unlabelled=args.hide_unlabelled_pixels,
                            save_name=f"{run_name}_test_patch_{g_idx}",
                            raw_patch=raw_patch,
                            patch_info=patch_id,
                            num_classes=args.num_classes,
                        )
                        plt.close('all')
                        vis_count += 1

                if (gt > 0).sum() < 100:
                    continue
                mask      = (gt > 0) & (gt < num_classes)
                pred_flat = class_maps[b][mask]
                true_flat = gt[mask]
                conf_flat = conf_maps[b][mask]

                np.add.at(conf_matrix, (true_flat, pred_flat), 1)
                for m in range(decoder.M):
                    np.add.at(head_conf_matrices[m], (true_flat, head_preds_np[m, b][mask]), 1)

                bin_indices = np.digitize(conf_flat, bin_boundaries[1:-1])
                for bin_idx in range(num_bins):
                    in_bin = bin_indices == bin_idx
                    if in_bin.sum() > 0:
                        bin_conf_sums[bin_idx] += conf_flat[in_bin].sum()
                        bin_acc_sums[bin_idx]  += (pred_flat[in_bin] == true_flat[in_bin]).sum()
                        bin_counts[bin_idx]    += in_bin.sum()
                patch_count += 1

    iou_per_class = np.zeros(num_classes - 1)
    present = []
    for c in range(1, num_classes):
        tp    = conf_matrix[c, c]
        fp    = conf_matrix[:, c].sum() - tp
        fn    = conf_matrix[c, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            iou_per_class[c - 1] = tp / denom
            present.append(c - 1)
    global_miou = float(np.mean(iou_per_class[present])) if present else 0.0

    class_pixel_counts = conf_matrix[1:, :].sum(axis=1)
    total_labelled = class_pixel_counts.sum()
    fw_iou = float((class_pixel_counts / max(total_labelled, 1) * iou_per_class).sum())

    global_nll = nll_sum / max(nll_count, 1)
    if auroc_entropy:
        all_ent = np.concatenate(auroc_entropy)
        all_err = np.concatenate(auroc_errors)
        global_auroc = float(roc_auc_score(all_err, all_ent)) if len(np.unique(all_err)) > 1 else 0.0
    else:
        global_auroc = 0.0

    # Decision-level diversity (M > 1 only; None otherwise)
    #   normalised disagreement (Fort et al. 2019): mean pairwise fraction of pixels where two heads
    #     predict different classes, divided by the ensemble error rate - disagreement relative to
    #     how much room for it there is, so weaker ensembles don't look more diverse just by erring more.
    #   error correlation ratio: per pair, double-fault rate / (e_i * e_j), averaged over pairs.
    #     1 = independent errors (ideal for averaging), >1 = heads fail on the same pixels.
    #     Raw double-fault would rise just because heads get weaker (masking, arch var) - this doesn't.
    #   oracle accuracy: fraction of pixels where at least one head is right (ceiling for any combiner).
    norm_disagreement = error_corr_ratio = oracle_acc = ens_acc_labelled = None
    auroc_epistemic_score = auroc_aleatoric_score = None
    if decoder.M > 1 and div_pixels > 0:
        n = float(div_pixels)
        head_err_rate = (head_errors / n).cpu().numpy()
        ens_err_rate = ens_errors.item() / n
        pair_dis = (pair_disagree / n).cpu().numpy()
        pair_df = (pair_double_fault / n).cpu().numpy()
        pairs = [(i, j) for i in range(decoder.M) for j in range(i + 1, decoder.M)]
        mean_disagreement = float(np.mean([pair_dis[i, j] for i, j in pairs]))
        norm_disagreement = mean_disagreement / ens_err_rate if ens_err_rate > 0 else None
        ratios = [pair_df[i, j] / (head_err_rate[i] * head_err_rate[j]) for i, j in pairs
                  if head_err_rate[i] > 0 and head_err_rate[j] > 0]
        error_corr_ratio = float(np.mean(ratios)) if ratios else None
        oracle_acc = oracle_correct.item() / n
        ens_acc_labelled = 1.0 - ens_err_rate
        if auroc_epistemic and len(np.unique(all_err)) > 1:
            auroc_epistemic_score = float(roc_auc_score(all_err, np.concatenate(auroc_epistemic)))
            auroc_aleatoric_score = float(roc_auc_score(all_err, np.concatenate(auroc_aleatoric)))

    # Per-head mIoU
    head_mious = []
    for m in range(decoder.M):
        h_iou = np.zeros(num_classes - 1)
        h_present = []
        for c in range(1, num_classes):
            tp = head_conf_matrices[m][c, c]
            fp = head_conf_matrices[m][:, c].sum() - tp
            fn = head_conf_matrices[m][c, :].sum() - tp
            denom = tp + fp + fn
            if denom > 0:
                h_iou[c - 1] = tp / denom
                h_present.append(c - 1)
        head_mious.append(float(np.mean(h_iou[h_present])) if h_present else 0.0)

    # UQ decomposition
    mean_total_ent    = total_ent_sum / max(uq_count, 1)
    mean_aleatoric    = aleatoric_sum / max(uq_count, 1)
    mean_epistemic    = max(mean_total_ent - mean_aleatoric, 0.0)
    mean_pairwise_jsd = jsd_sum / max(uq_count * n_pairs, 1) if n_pairs > 0 else 0.0

    global_acc = np.diag(conf_matrix).sum() / max(conf_matrix.sum(), 1)

    bin_accs  = np.where(bin_counts > 0, bin_acc_sums / bin_counts, 0.0)
    bin_confs = np.where(bin_counts > 0, bin_conf_sums / bin_counts, 0.0)
    total_samples = bin_counts.sum()
    global_ece = (np.sum(bin_counts * np.abs(bin_accs - bin_confs)) / total_samples
                  if total_samples > 0 else 0.0)
    plot_reliability_diagram(bin_accs, save_name=f"{run_name}_reliability", bin_confs=bin_confs, bin_weights=bin_counts)

    log_msg(f"REBEN TEST RESULTS ({patch_count} patches):")
    log_msg(f"Global mIoU: {global_miou:.4f} | fw-IoU: {fw_iou:.4f} | "
            f"Acc: {global_acc:.4f} | ECE: {global_ece:.4f} | "
            f"NLL: {global_nll:.4f} | AUROC: {global_auroc:.4f}")
    log_msg(f"Uncertainty: total={mean_total_ent:.4f} | aleatoric={mean_aleatoric:.4f} | "
            f"epistemic={mean_epistemic:.4f} | pairwise_JSD={mean_pairwise_jsd:.4f}")
    log_msg(f"Per-head mIoU: {' | '.join(f'head{m}={v:.4f}' for m, v in enumerate(head_mious))}")
    if norm_disagreement is not None or error_corr_ratio is not None:
        fmt = lambda v: f"{v:.4f}" if v is not None else "n/a"
        log_msg(f"Diversity: norm_disagreement={fmt(norm_disagreement)} | error_corr_ratio={fmt(error_corr_ratio)} | "
                f"oracle_acc={fmt(oracle_acc)} (ensemble acc on same pixels={fmt(ens_acc_labelled)}) | "
                f"AUROC epistemic={fmt(auroc_epistemic_score)} aleatoric={fmt(auroc_aleatoric_score)} "
                f"total={global_auroc:.4f}")
    log_msg("Per-class IoU (descending frequency):")
    freq_order = np.argsort(class_pixel_counts)[::-1]
    for class_idx in freq_order:
        log_msg(f"  {class_names[class_idx + 1]}: {iou_per_class[class_idx]:.4f}")

    runs_dir = os.path.join(os.getenv("OUT_DIR", "results"), "runs")
    os.makedirs(runs_dir, exist_ok=True)
    results = {
        "run_name": run_name,
        "diversity_methods": args.diversity_methods,
        "lam_jsd": args.lam_jsd,
        "lam_pearson": args.lam_pearson,
        "lam_orth": args.lam_orth,
        "global_miou": float(global_miou),
        "global_fwiou": fw_iou,
        "global_accuracy": float(global_acc),
        "global_ece": float(global_ece),
        "global_nll": global_nll,
        "global_auroc": global_auroc,
        "mean_total_entropy": mean_total_ent,
        "mean_aleatoric": mean_aleatoric,
        "mean_epistemic": mean_epistemic,
        "mean_pairwise_jsd": mean_pairwise_jsd,
        "normalised_disagreement": norm_disagreement,
        "error_correlation_ratio": error_corr_ratio,
        "oracle_accuracy": oracle_acc,
        "ensemble_accuracy_labelled": ens_acc_labelled,
        "auroc_epistemic": auroc_epistemic_score,
        "auroc_aleatoric": auroc_aleatoric_score,
        "per_head_miou": {f"head_{m}": v for m, v in enumerate(head_mious)},
        "num_patches": patch_count,
        "per_class_iou": {class_names[i + 1]: float(iou) for i, iou in enumerate(iou_per_class)},
        "confusion_matrix": conf_matrix.tolist(),
    }
    results_path = os.path.join(runs_dir, f"{run_name}_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log_msg(f"Results saved to {results_path}")
    plot_confusion_matrix(results_path, save_name=f"{run_name}_confusion")
    return results


def evaluate_student_test_set_reben(encoder_model, student_model, test_loader, args, run_name):
    """
    Evaluate a trained StudentHead (AS4) on the reBEN test split. test_loader yields
    raw images (not pre-baked embeddings), so the encoder forward pass runs here first —
    mirrors utils.misc.evaluate_student_test_set, adapted for the e2e pipeline.
    """
    encoder_model.eval()
    student_model.eval()

    num_classes = args.num_classes
    class_names = REBEN_CLASSES
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    num_bins = 10
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_conf_sums = np.zeros(num_bins)
    bin_acc_sums  = np.zeros(num_bins, dtype=np.int64)
    bin_counts    = np.zeros(num_bins, dtype=np.int64)
    patch_count = 0
    nll_sum = 0.0
    nll_count = 0
    auroc_entropy = []
    auroc_errors  = []
    # Seeded uniform pixel sample from every batch (see utils.misc.auroc_pixel_sample) - was first 2M pixels
    auroc_per_batch = auroc_pixels_per_batch(test_loader)
    auroc_gen = torch.Generator().manual_seed(0)

    # Dirichlet uncertainty decomposition aggregates — mirrors the teacher's
    # mean_total_ent/mean_aleatoric/mean_epistemic so the student's headline epistemic
    # share is reported alongside the teacher's, not just used transiently for the figure
    total_ent_sum = 0.0
    aleatoric_sum = 0.0
    uq_count = 0

    # 3 GLOBAL indices for the qualitative student figure — at least 90% labelled,
    # fresh random draw each run (see _select_visualization_patches docstring)
    vis_global_indices = set(_select_visualization_patches(test_loader.dataset, num_vis=6, max_unlabelled_frac=0.10))
    vis_count = 0

    with torch.no_grad():
        for batch_idx, (test_imgs, test_masks) in enumerate(test_loader):
            test_imgs = test_imgs.to(DEVICE)

            with torch.cuda.amp.autocast():
                features = get_encoder_representation_partial(test_imgs, encoder_model, waves=S2_WAVES)
                alphas = student_model(features)                    # [B, K, H, W]
            alphas = alphas.float()
            alpha0 = alphas.sum(dim=1, keepdim=True)                 # [B, 1, H, W]
            mean_probs = alphas / alpha0                             # [B, K, H, W]

            # Dirichlet uncertainty decomposition — needed for the qualitative figure below,
            # mirrors utils.misc.evaluate_student_test_set's FBP version exactly
            alpha0_sq = alpha0.squeeze(1)                                              # [B, H, W]
            total_entropy_map = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=1)     # [B, H, W]
            aleatoric_map = (torch.digamma(alpha0_sq + 1)
                             - (mean_probs * torch.digamma(alphas + 1)).sum(dim=1))     # [B, H, W]
            epistemic_map = (total_entropy_map - aleatoric_map).clamp(min=0)           # [B, H, W]

            test_masks_t = test_masks.to(DEVICE).long()
            labelled_t = test_masks_t > 0
            if labelled_t.any():
                log_probs = torch.log(mean_probs.clamp(min=1e-10))
                gt_idx = test_masks_t.unsqueeze(1).clamp(0, num_classes - 1)
                nll_sum += (-log_probs.gather(1, gt_idx).squeeze(1)[labelled_t]).sum().item()
                nll_count += labelled_t.sum().item()
                auroc_t = auroc_pixel_sample(labelled_t, auroc_per_batch, auroc_gen)
                ent_t = -(mean_probs * torch.log(mean_probs.clamp(min=1e-10))).sum(dim=1)
                err_t = (torch.argmax(mean_probs, dim=1) != test_masks_t).float()
                auroc_entropy.append(ent_t[auroc_t].cpu().numpy())
                auroc_errors.append(err_t[auroc_t].cpu().numpy())
                total_ent_sum += total_entropy_map[labelled_t].sum().item()
                aleatoric_sum += aleatoric_map[labelled_t].sum().item()
                uq_count += labelled_t.sum().item()

            class_maps = torch.argmax(mean_probs, dim=1).cpu().numpy()
            conf_maps  = torch.max(mean_probs, dim=1)[0].cpu().numpy()

            masks_np = test_masks.numpy()
            for b in range(test_imgs.shape[0]):
                gt = masks_np[b]

                if vis_count < 3:
                    g_idx = batch_idx * test_loader.batch_size + b
                    if g_idx in vis_global_indices:
                        raw_img = test_imgs[b].cpu().numpy()
                        raw_patch = (raw_img - raw_img.min()) / (raw_img.max() - raw_img.min() + 1e-10)
                        raw_patch = np.transpose(raw_patch, (1, 2, 0))

                        patch_dir, _, _ = test_loader.dataset.get_patch_info(g_idx)
                        patch_id = Path(patch_dir).name

                        visualise_student_uncertainty(
                            class_map=class_maps[b],
                            total_entropy=total_entropy_map[b],
                            aleatoric=aleatoric_map[b],
                            epistemic=epistemic_map[b],
                            alpha0_map=alpha0_sq[b],
                            ground_truth=gt,
                            hide_unlabelled=args.hide_unlabelled_pixels,
                            save_name=f"{run_name}_patch_{g_idx}",
                            raw_patch=raw_patch,
                            patch_info=patch_id,
                            num_classes=args.num_classes,
                        )
                        plt.close('all')
                        vis_count += 1

                if (gt > 0).sum() < 100:
                    continue
                mask = (gt > 0) & (gt < num_classes)
                pred_flat = class_maps[b][mask]
                true_flat = gt[mask]
                conf_flat = conf_maps[b][mask]

                np.add.at(conf_matrix, (true_flat, pred_flat), 1)

                bin_indices = np.digitize(conf_flat, bin_boundaries[1:-1])
                for bin_idx in range(num_bins):
                    in_bin = bin_indices == bin_idx
                    if in_bin.sum() > 0:
                        bin_conf_sums[bin_idx] += conf_flat[in_bin].sum()
                        bin_acc_sums[bin_idx]  += (pred_flat[in_bin] == true_flat[in_bin]).sum()
                        bin_counts[bin_idx]    += in_bin.sum()
                patch_count += 1

    iou_per_class = np.zeros(num_classes - 1)
    present = []
    for c in range(1, num_classes):
        tp    = conf_matrix[c, c]
        fp    = conf_matrix[:, c].sum() - tp
        fn    = conf_matrix[c, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            iou_per_class[c - 1] = tp / denom
            present.append(c - 1)
    global_miou = float(np.mean(iou_per_class[present])) if present else 0.0

    class_pixel_counts = conf_matrix[1:, :].sum(axis=1)
    total_labelled = class_pixel_counts.sum()
    fw_iou = float((class_pixel_counts / max(total_labelled, 1) * iou_per_class).sum())

    global_nll = nll_sum / max(nll_count, 1)
    if auroc_entropy:
        all_ent = np.concatenate(auroc_entropy)
        all_err = np.concatenate(auroc_errors)
        global_auroc = float(roc_auc_score(all_err, all_ent)) if len(np.unique(all_err)) > 1 else 0.0
    else:
        global_auroc = 0.0

    global_acc = float(np.diag(conf_matrix)[1:].sum() / max(conf_matrix[1:, :].sum(), 1))

    bin_accs  = np.where(bin_counts > 0, bin_acc_sums / bin_counts, 0.0)
    bin_confs = np.where(bin_counts > 0, bin_conf_sums / bin_counts, 0.0)
    total_samples = bin_counts.sum()
    global_ece = (np.sum(bin_counts * np.abs(bin_accs - bin_confs)) / total_samples
                  if total_samples > 0 else 0.0)
    plot_reliability_diagram(bin_accs, save_name=f"{run_name}_reliability", bin_confs=bin_confs, bin_weights=bin_counts)

    mean_total_ent = total_ent_sum / max(uq_count, 1)
    mean_aleatoric = aleatoric_sum / max(uq_count, 1)
    mean_epistemic = max(mean_total_ent - mean_aleatoric, 0.0)

    log_msg(f"REBEN STUDENT TEST RESULTS ({patch_count} patches):")
    log_msg(f"Global mIoU: {global_miou:.4f} | fw-IoU: {fw_iou:.4f} | Acc: {global_acc:.4f} | "
            f"ECE: {global_ece:.4f} | NLL: {global_nll:.4f} | AUROC: {global_auroc:.4f}")
    log_msg(f"Uncertainty: total={mean_total_ent:.4f} | aleatoric={mean_aleatoric:.4f} | epistemic={mean_epistemic:.4f}")
    log_msg("Per-class IoU (descending frequency):")
    freq_order = np.argsort(class_pixel_counts)[::-1]
    for class_idx in freq_order:
        log_msg(f"  {class_names[class_idx + 1]}: {iou_per_class[class_idx]:.4f}")

    runs_dir = os.path.join(os.getenv("OUT_DIR", "results"), "runs")
    os.makedirs(runs_dir, exist_ok=True)
    results = {
        "run_name": run_name,
        "global_miou": global_miou,
        "global_fwiou": fw_iou,
        "global_accuracy": global_acc,
        "global_ece": float(global_ece),
        "global_nll": global_nll,
        "global_auroc": global_auroc,
        "mean_total_entropy": mean_total_ent,
        "mean_aleatoric": mean_aleatoric,
        "mean_epistemic": mean_epistemic,
        "num_patches": patch_count,
        "per_class_iou": {class_names[i + 1]: float(iou) for i, iou in enumerate(iou_per_class)},
        "confusion_matrix": conf_matrix.tolist(),
    }
    results_path = os.path.join(runs_dir, f"{run_name}_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log_msg(f"Student results saved to {results_path}")
    plot_confusion_matrix(results_path, save_name=f"{run_name}_confusion")

    return results


def evaluate_uncertainty_correlation_reben(encoder_model, decoder, student_model, test_loader, args, run_name):
    """
    Compares spatial layout of teacher (ensemble) vs student (Dirichlet) uncertainty
    maps for reBEN e2e — mirrors utils.misc.evaluate_uncertainty_correlation, adapted
    to run the encoder once per batch and share features between teacher and student
    rather than encoding twice.
    """
    encoder_model.eval()
    decoder.eval()
    student_model.eval()

    epi_corr_sum = 0.0
    epi_corr_count = 0
    alea_corr_sum = 0.0
    alea_corr_count = 0
    total_corr_sum = 0.0
    total_corr_count = 0
    skipped_degenerate = 0
    patch_count = 0

    with torch.no_grad():
        for test_imgs, test_masks in test_loader:
            test_imgs = test_imgs.to(DEVICE)

            with torch.cuda.amp.autocast():
                features = get_encoder_representation_partial(test_imgs, encoder_model, waves=S2_WAVES)
                all_preds = decoder(features)          # [M, B, K, H, W], already 224x224
                alphas = student_model(features)        # [B, K, H, W]

            all_preds = all_preds.float()
            alphas = alphas.float()

            teacher_head_probs = torch.softmax(all_preds, dim=2)
            teacher_mean_probs = teacher_head_probs.mean(dim=0)                # [B, K, H, W]
            teacher_total_ent = -(teacher_mean_probs * torch.log(teacher_mean_probs.clamp(min=1e-10))).sum(dim=1)
            teacher_aleatoric = torch.zeros_like(teacher_total_ent)
            for m in range(decoder.M):
                hp = teacher_head_probs[m]
                teacher_aleatoric += -(hp * torch.log(hp.clamp(1e-10))).sum(dim=1)
            teacher_aleatoric /= decoder.M
            teacher_epistemic = (teacher_total_ent - teacher_aleatoric).clamp(min=0)

            alpha0 = alphas.sum(dim=1, keepdim=True)
            student_mean_probs = alphas / alpha0
            alpha0_sq = alpha0.squeeze(1)
            student_total_ent = -(student_mean_probs * torch.log(student_mean_probs + 1e-10)).sum(dim=1)
            student_aleatoric = (torch.digamma(alpha0_sq + 1)
                                  - (student_mean_probs * torch.digamma(alphas + 1)).sum(dim=1))
            student_epistemic = (student_total_ent - student_aleatoric).clamp(min=0)

            teacher_epi_np = teacher_epistemic.cpu().numpy()
            teacher_alea_np = teacher_aleatoric.cpu().numpy()
            teacher_total_np = teacher_total_ent.cpu().numpy()
            student_epi_np = student_epistemic.cpu().numpy()
            student_alea_np = student_aleatoric.cpu().numpy()
            student_total_np = student_total_ent.cpu().numpy()

            masks_np = test_masks.numpy()
            for b in range(test_imgs.shape[0]):
                gt = masks_np[b]
                mask = gt > 0
                if mask.sum() < 100:
                    continue
                patch_count += 1

                epi_rho, _ = spearmanr(teacher_epi_np[b][mask], student_epi_np[b][mask])
                if not math.isnan(epi_rho):
                    epi_corr_sum += epi_rho
                    epi_corr_count += 1
                else:
                    skipped_degenerate += 1

                alea_rho, _ = spearmanr(teacher_alea_np[b][mask], student_alea_np[b][mask])
                if not math.isnan(alea_rho):
                    alea_corr_sum += alea_rho
                    alea_corr_count += 1
                else:
                    skipped_degenerate += 1

                total_rho, _ = spearmanr(teacher_total_np[b][mask], student_total_np[b][mask])
                if not math.isnan(total_rho):
                    total_corr_sum += total_rho
                    total_corr_count += 1
                else:
                    skipped_degenerate += 1

    mean_epi_corr = epi_corr_sum / max(epi_corr_count, 1)
    mean_alea_corr = alea_corr_sum / max(alea_corr_count, 1)
    mean_total_corr = total_corr_sum / max(total_corr_count, 1)

    log_msg(f"REBEN TEACHER/STUDENT UNCERTAINTY CORRELATION ({patch_count} patches, {skipped_degenerate} degenerate skipped):")
    log_msg(f"Mean Spearman epistemic corr: {mean_epi_corr:.4f} | Mean Spearman aleatoric corr: {mean_alea_corr:.4f} | "
            f"Mean Spearman total corr: {mean_total_corr:.4f}")

    runs_dir = os.path.join(os.getenv("OUT_DIR", "results"), "runs")
    os.makedirs(runs_dir, exist_ok=True)
    results = {
        "run_name": run_name,
        "mean_epistemic_spearman": mean_epi_corr,
        "mean_aleatoric_spearman": mean_alea_corr,
        "mean_total_spearman": mean_total_corr,
        "num_patches": patch_count,
        "num_epistemic_correlations": epi_corr_count,
        "num_aleatoric_correlations": alea_corr_count,
        "num_total_correlations": total_corr_count,
    }
    results_path = os.path.join(runs_dir, f"{run_name}_uncertainty_correlation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log_msg(f"Uncertainty correlation results saved to {results_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="reBEN end-to-end partial-unfreeze training")

    # Paths
    parser.add_argument("--s2_root",       type=str, required=True,
                        help="Path to BigEarthNet-S2/ directory")
    parser.add_argument("--ref_root",      type=str, required=True,
                        help="Path to Reference_Maps/ directory")
    parser.add_argument("--metadata_path", type=str, required=True,
                        help="Path to metadata.parquet")

    # Data filters
    parser.add_argument("--include_snow",  action="store_true",
                        help="Include patches flagged as containing seasonal snow")
    parser.add_argument("--include_cloud", action="store_true",
                        help="Include patches flagged as containing cloud or shadow")
    parser.add_argument("--exclude_countries", nargs="+", default=None,
                        help="Drop these countries (metadata 'country' column) from train/val/test before the "
                             "max_patches cut - held-out-country geographic-shift experiments. Default: none.")

    # Model
    parser.add_argument("--ensemble_size",     type=int,   default=5)
    parser.add_argument("--decoder_embed_dim", type=int,   default=512)
    parser.add_argument("--architecture_variation", action="store_true",
                         help="Per-head decoder architecture variation (depth/width), matching the FBP mechanism")
    parser.add_argument("--use_variational_bottleneck", action="store_true",
                         help="Per-head variational bottleneck between encoder and decoder heads, matching the FBP mechanism")
    parser.add_argument("--lam_kl", type=float, default=0.0, help="Weight on the variational bottleneck's KL loss term")
    parser.add_argument("--sigma_prior", type=float, default=1.0, help="Prior std for the variational bottleneck's KL term")
    parser.add_argument("--num_classes",       type=int,   default=20)
    parser.add_argument("--n_unfrozen_blocks", type=int,   default=4)
    parser.add_argument("--clay_native_forward", action="store_true",
                        help="Run Clay as its own Encoder.forward does: GSD-scaled position encoding, cls token, single final "
                             "norm (implies --clay_single_norm). Off by default = the original no-position-encoding path of "
                             "every existing embedding/checkpoint; a model trained with it on must be evaluated with it on.")
    parser.add_argument("--clay_normalise_s2", action="store_true",
                        help="z-score the S2 DN with Clay's sentinel-2-l2a band stats instead of DN/10000. Off by default = every "
                             "existing model; a model trained with it on must be evaluated with it on.")
    parser.add_argument("--clay_single_norm", action="store_true",
                        help="Skip the second application of Clay's final LayerNorm (its transformer already applies it). "
                             "Off by default to match all existing embeddings/checkpoints; a model trained with it on "
                             "must also be evaluated with it on.")

    # Training
    parser.add_argument("--num_epochs",    type=int,   default=50)
    parser.add_argument("--batch_size",    type=int,   default=16)
    parser.add_argument("--num_workers",   type=int,   default=8,
                        help="DataLoader worker processes for train/val/test loaders. Found (23/09) that the "
                             "old hardcoded 4 was leaving the job I/O-bound - nvidia-smi dmon showed the GPU "
                             "idle ~70% of the time, bursting to 90%+ only when a batch was ready - despite "
                             "8 CPUs being allocated per job. Default bumped to 8 to match that allocation.")
    parser.add_argument("--lr_encoder",   type=float, default=1e-6)
    parser.add_argument("--lr_decoder",   type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int,   default=5)
    parser.add_argument("--lr_schedule", type=str, default="plateau", choices=["plateau", "cosine"],
                        help="plateau: warmup then halve lr after 5 epochs without a new best val loss "
                             "(original behaviour). cosine: warmup then cosine decay to "
                             "lr_min_ratio * base lr at the final epoch, identical for every run.")
    parser.add_argument("--lr_min_ratio", type=float, default=0.01,
                        help="Cosine schedule only: final lr as a fraction of each group's base lr.")
    parser.add_argument("--hide_unlabelled_pixels", action="store_true")
    parser.add_argument("--compile", action="store_true",
                        help="Wrap the encoder transformer and decoder in torch.compile(). Profiled "
                             "(29/09) at ~6.6%% real per-step speedup by fusing many small casting "
                             "ops that autocast otherwise dispatches separately - modest, not "
                             "dramatic, confirmed via torch.profiler before adding here. Only tested "
                             "against the M=1/no-diversity/no-student config; bottleneck and "
                             "student are not wrapped, scope matches what was actually profiled.")

    # Loss
    parser.add_argument("--use_focal_loss", action="store_true")
    parser.add_argument("--focal_gamma",    type=float, default=2.0)

    # Diversity
    parser.add_argument("--diversity_methods", type=str, nargs="+", default=[], choices=["jsd", "pearson", "orthogonality"],
                        help="One or more diversity methods to combine")
    parser.add_argument("--lam_jsd",     type=float, default=0.0)
    parser.add_argument("--head_mask_prob", type=float, default=1.0,
                        help="Per-head sample masking (Bootstrapped DQN, Osband et al. 2016): each head's task "
                             "loss only uses a random fraction p of each batch's patches, so heads learn from "
                             "different data despite one shared encoder pass. 1.0 = off (original behaviour).")
    parser.add_argument("--head_mask_mode", type=str, default="batch", choices=["batch", "fixed"],
                        help="batch: new random masks every batch (each head gets its own training noise but "
                             "sees all data over an epoch). fixed: each patch is permanently assigned to a random "
                             "subset of heads for the whole run (bagging-like: heads see different data).")
    parser.add_argument("--head_mask_seed", type=int, default=0,
                        help="Seed for the fixed per-patch masks, so a resume reproduces the same assignment.")
    parser.add_argument("--no_mean_logit_loss", action="store_true",
                        help="Drop the ensemble-mean (averaged-logit) term from the task loss, leaving the plain "
                             "average of per-head losses as in a standard deep ensemble.")
    parser.add_argument("--lam_pearson", type=float, default=0.0)
    parser.add_argument("--lam_orth",    type=float, default=0.0)

    # AS4 in-parallel student
    parser.add_argument("--train_student", action="store_true", help="Train AS4 StudentHead in parallel with teacher ensemble")
    parser.add_argument("--student_warmup_epochs", type=int, default=10, help="Epochs to train teacher only before student starts updating")
    parser.add_argument("--original_num_epochs", type=int, default=None,
                        help="Set ONLY when extending a finished run to a larger --num_epochs: the run's "
                             "original num_epochs. The student then gets a cosine warm restart over the "
                             "added epochs and its EnDD temperature stays at 1.0 for them (same rule as "
                             "the FBP pipeline). Keep passing it on walltime resumes of the extended run.")
    parser.add_argument("--student_T_start", type=float, default=4.0, help="Initial temperature for EnDD teacher softmax annealing, linearly anneals to 1.0 over the student's training window")

    # Resume
    parser.add_argument("--resume",              action="store_true")
    parser.add_argument("--resume_decoder_path", type=str, default=None)
    parser.add_argument("--resume_encoder_path", type=str, default=None)
    parser.add_argument("--resume_student_path", type=str, default=None)
    parser.add_argument("--resume_epoch",        type=int, default=0)

    # Misc
    parser.add_argument("--run_name",    type=str, default="reben_e2e")
    parser.add_argument("--max_patches", type=int, default=None,
                        help="Limit train patches for QA runs (val/test get max_patches//5)")
    parser.add_argument("--max_val_patches", type=int, default=None,
                        help="Cap val patches independently of --max_patches")
    parser.add_argument("--eval_checkpoint", type=str, default="best", choices=["best", "final"],
                        help="best (original): reload the val-loss best decoder/encoder/student checkpoints for "
                             "evaluation. final: evaluate the final-epoch weights.")
    parser.add_argument("--snapshot_epochs", type=int, nargs="+", default=None,
                        help="Epochs (1-based, e.g. 20 40 60) at which to keep a permanent copy of the decoder/encoder"
                             "/student weights as <run_name>_ep<N>_*.pth, for learning-curve evaluation with "
                             "reeval_auroc.py. Off by default.")

    args = parser.parse_args()
    train_e2e_reben(args)
