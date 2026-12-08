from models.ensemble import *
from utils.misc import *
from configs.config import *
from utils.profile_flops import ensure_flops_profile, start_compute_tracking, record_compute_cost
import json
import time
from datetime import datetime


def _bn_snapshot(module):
    """Per-channel running_mean/running_var for every BatchNorm2d in module — cheap to clone every batch."""
    return {name: (m.running_mean.clone(), m.running_var.clone())
            for name, m in module.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}


def _bn_restore(module, snapshot):
    """Undo a forward pass's BatchNorm running-stat update after a non-finite loss.

    Unlike the AMP/GradScaler-protected reBEN/SAR pipelines, this training loop has no GradScaler
    at all — a non-finite loss would otherwise flow straight through backward()/optimizer.step()
    and permanently corrupt the decoder's weights, not just BatchNorm running stats (confirmed as
    the actual failure mode in the AS3/AS4 80-epoch extension crashes, 27/09). Skipping the batch
    (via the isfinite check at the call site) already prevents that; this additionally reverts the
    one persistent side effect a forward pass leaves behind regardless of whether backward ever
    runs — running_mean/running_var update unconditionally in train mode.
    """
    for name, m in module.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d) and name in snapshot:
            mean, var = snapshot[name]
            m.running_mean.copy_(mean)
            m.running_var.copy_(var)


def _ensemble_forward(decoder_model, features, bottleneck=None):
    """Runs the M-head ensemble forward pass. With a bottleneck, each head samples from
    its own per-head distribution. The student always trains on the raw encoder features
    (never a bottleneck-derived embedding), so its input distribution is identical whether
    or not the bottleneck is active. Also returns the mean learned std across heads/pixels
    (0 when no bottleneck), purely for diagnostic logging of whether the bottleneck is
    collapsing its injected noise toward zero over training."""
    if bottleneck is not None:
        mus, logvars, kl = bottleneck(features)
        z_samples = bottleneck.sample(mus, logvars)
        all_preds = torch.stack([decoder_model.heads[m](z_samples[m]) for m in range(decoder_model.M)])
        mean_std = torch.stack([lv.exp().sqrt().mean() for lv in logvars]).mean()
        return all_preds, kl, mean_std
    else:
        zero = torch.tensor(0.0, device=features.device)
        return decoder_model(features), zero, zero


def student_step(student_model, student_optimizer, features, teacher_logits_detached, temperature=1.0,
                 scaler=None, use_amp=False):
    """Single batch update for the AS4 student. Teacher logits must already be detached.
    With use_amp, the student's forward runs under fp16 autocast and the EnDD loss is computed in
    fp32 (same split as train_e2e_reben.py); scaler must then be the student's own GradScaler."""
    student_optimizer.zero_grad()
    with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
        alphas = student_model(features)
    loss = endd_loss(alphas.float(), teacher_logits_detached.float(), temperature=temperature)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(student_optimizer)
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
        scaler.step(student_optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
        student_optimizer.step()
    return loss.item()


def student_val_epoch(student_model, teacher_model, val_loader, temperature=1.0, bottleneck=None, use_amp=False):
    """Compute student EnDD loss on the validation set."""
    student_model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for features, _ in val_loader:
            features = features.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                teacher_logits, _, _ = _ensemble_forward(teacher_model, features, bottleneck)
                alphas = student_model(features)
            total_loss += endd_loss(alphas.float(), teacher_logits.float(), temperature=temperature).item()
    return total_loss / len(val_loader)


def _to_224(x):
    """Upsample logits to the 224x224 label resolution - skipped when they're already there.
    Every current decoder head already ends in its own upsample to 224x224, so the call here
    used to be a same-size bilinear pass (an exact copy, but 11 full-resolution copies per batch)."""
    if x.shape[-2:] == (224, 224):
        return x
    return F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)


def _restart_cosine(optimizer, base_lrs, n_epochs):
    """Fresh cosine schedule from base_lrs down to eta_min over n_epochs (an explicit SGDR-style
    warm restart). optimizer.load_state_dict restores the old run's already-annealed lr (~1e-6),
    and CosineAnnealingLR's chainable form starts from whatever group['lr'] is, so lr has to be
    reset to the base value by hand or the new schedule would just sit at eta_min."""
    for group, lr in zip(optimizer.param_groups, base_lrs):
        group['lr'] = lr
        group['initial_lr'] = lr
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs), eta_min=1e-6)


def train_model(decoder_model, train_loader, val_loader, criterion, optimizer, input_dict,
                student_model=None, student_optimizer=None, student_scheduler=None, flops_profile=None,
                bottleneck=None, bagged_train_loaders=None):
    num_epochs = input_dict["num_epochs"]
    #lambda_div = input_dict["lambda_div"]
    #enforce_diversity = input_dict["enforce_diversity"]
    resume = input_dict["resume"]
    diversity_methods = input_dict.get("diversity_methods", [])
    lam_jsd = input_dict.get("lam_jsd", 0.0)
    lam_pearson = input_dict.get("lam_pearson", 0.0)
    lam_orth = input_dict.get("lam_orth", 0.0)
    lam_kl = input_dict.get("lam_kl", 0.0)

    if bagged_train_loaders is not None:
        # Per-head bagging gives every head a genuinely different batch each step, which
        # breaks anything that needs heads aligned on the same input: JSD/Pearson/orthogonality
        # diversity losses compare heads pixel-for-pixel against each other, the bottleneck's
        # per-head sampling and the in-parallel student both read one shared `features` tensor.
        # Fail fast here rather than silently produce a meaningless run.
        assert bottleneck is None, \
            "--data_bagging is not yet supported combined with --use_variational_bottleneck (its sampling assumes one shared encoder input across heads)"
        assert student_model is None, \
            "--data_bagging is not yet supported combined with --train_student (student training assumes one shared batch across heads)"
        assert not diversity_methods, \
            "--data_bagging is not yet supported combined with --diversity_methods (JSD/Pearson/orthogonality all require heads to share the same input to compare against each other)"

    run_name = input_dict.get("run_name", "run")
    runs_dir = os.path.join(os.getenv("OUT_DIR", "results"), "runs")
    os.makedirs(runs_dir, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{run_name}_last_checkpoint.pth"
    loss_history = {"train": [], "val": []}

    decoder_model.train()
    optimizer.zero_grad()
    save_interval = 5
    decoder_model.to(DEVICE)
    head_tracker = HeadLossTracker(decoder_model.M, DEVICE)  # per-head train/val losses + ensemble val NLL
    start_epoch = 0
    # Epoch the student's EnDD temperature finishes annealing at - the run's own num_epochs unless
    # this is an extension, in which case it stays at the original run's end (T held at 1.0 after).
    temperature_end_epoch = num_epochs
    best_val_loss = float('inf')
    best_student_val_loss = float('inf')
    student_warmup_epochs = input_dict.get("student_warmup_epochs", 10)
    student_T_start = input_dict.get("student_T_start", 4.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    # Mixed precision (--amp): forward passes under fp16 autocast so the heads' convolutions run on
    # tensor cores; losses/softmax stay fp32 (autocast's own rules, plus explicit .float() for the
    # diversity and EnDD losses as in the reBEN/SAR scripts); fp32 master weights. GradScalers guard
    # fp16 gradients against underflow. With amp off these are disabled no-ops, i.e. plain fp32.
    use_amp = bool(input_dict.get("amp", False))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    student_scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if student_model is not None else None
    if use_amp:
        log_msg("Mixed precision (fp16 autocast + GradScaler) enabled")
    no_mean_logit_loss = bool(input_dict.get("no_mean_logit_loss", False))
    if no_mean_logit_loss:
        log_msg("Ensemble-mean (averaged-logit) task loss term disabled: per-head losses only")
    snapshot_epochs = input_dict.get("snapshot_epochs") or []
    if snapshot_epochs:
        log_msg(f"Weight snapshots (--snapshot_epochs) will be kept at epochs {snapshot_epochs}")

    # Per-head sample masking (--head_mask_prob < 1): each head's task loss only sees a fraction p of
    # the batch. fixed mode draws one [N, M] assignment for the whole run (seeded, so a resume
    # reproduces it); with --head_mask_unit image all patches of one training image share a row.
    head_mask_prob = input_dict.get("head_mask_prob", 1.0)
    use_head_masks = head_mask_prob < 1.0
    fixed_head_masks = None
    if use_head_masks:
        assert bagged_train_loaders is None,             "--head_mask_prob is not supported combined with --data_bagging (both give heads different data)"
        head_mask_mode = input_dict.get("head_mask_mode", "batch")
        head_mask_unit = input_dict.get("head_mask_unit", "patch")
        if head_mask_mode == "fixed":
            base_ds = train_loader.dataset.ds  # WithIndex wrapper -> BakedFeatureDataset
            g = torch.Generator().manual_seed(input_dict.get("head_mask_seed", 0))
            if head_mask_unit == "image":
                n_images = len(base_ds.file_paths)
                patches_per_image = len(base_ds) // n_images
                image_masks = torch.rand(n_images, decoder_model.M, generator=g) < head_mask_prob
                fixed_head_masks = image_masks.repeat_interleave(patches_per_image, dim=0).to(DEVICE)
                log_msg(f"Fixed image-level masks: training images per head "
                        f"{image_masks.sum(dim=0).tolist()} of {n_images}")
            else:
                fixed_head_masks = (torch.rand(len(base_ds), decoder_model.M, generator=g)
                                    < head_mask_prob).to(DEVICE)  # [N, M]
        elif head_mask_unit == "image":
            log_msg("WARNING: --head_mask_unit image only applies to --head_mask_mode fixed; using per-patch batch masks")
        log_msg(f"Per-head sample masking: p={head_mask_prob}, mode={head_mask_mode}, unit={head_mask_unit} "
                f"(each head trains on ~{head_mask_prob * input_dict['batch_size']:.0f} of "
                f"{input_dict['batch_size']} patches per batch)")

    loss_history = {"train": [], "val": []}

    # Build checkpoint path
    if input_dict.get("checkpoint_path"):
        checkpoint_path = Path(input_dict["checkpoint_path"])
    else:
        checkpoint_path = CHECKPOINT_DIR / f"{run_name}_last_checkpoint.pth"

    if resume and checkpoint_path.exists():
        log_msg(f"--> Resuming from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        decoder_model.load_state_dict(checkpoint['model_state_dict'])
        base_lrs = list(scheduler.base_lrs)  # this run's configured lr, before the checkpoint overwrites it
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        # Only restore the saved schedule if it was aiming at the same final epoch as this run
        # (a plain walltime resume). Restoring it into an extended run also restores the old
        # T_max, and CosineAnnealingLR is periodic past T_max, so a 20->80 extension silently
        # cycled lr back up to its peak (confirmed T_max=20 in the AS3 20ep checkpoint, 30/09).
        # Checkpoints from before 'lr_schedule_end_epoch' was saved always started their
        # schedule at epoch 0, so their T_max is their end epoch.
        saved_sched = checkpoint.get('scheduler_state_dict')
        saved_end = checkpoint.get('lr_schedule_end_epoch', saved_sched['T_max'] if saved_sched else None)
        extending = saved_end != num_epochs
        # Carried forward from the checkpoint if an earlier extension already set it; otherwise the
        # original schedule end is this checkpoint's own end. Unknown (very old checkpoint with no
        # scheduler state) falls back to num_epochs, i.e. the previous behaviour.
        temperature_end_epoch = min(checkpoint.get('temperature_end_epoch', saved_end or num_epochs), num_epochs)
        if not extending:
            scheduler.load_state_dict(saved_sched)
            log_msg(f"--> Resumed LR scheduler state (lr={optimizer.param_groups[0]['lr']:.2e})")
        else:
            scheduler = _restart_cosine(optimizer, base_lrs, num_epochs - start_epoch)
            log_msg(f"--> Schedule end changed ({saved_end} -> {num_epochs}): warm-restarting cosine "
                    f"over epochs {start_epoch + 1}-{num_epochs} (lr={optimizer.param_groups[0]['lr']:.2e} -> 1e-06)")
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        best_student_val_loss = checkpoint.get('best_student_val_loss', float('inf'))
        # Only present in checkpoints saved by an --amp run; a fp32 checkpoint resumed with --amp
        # simply starts the scaler at its default scale (it recalibrates within a few steps).
        if use_amp and checkpoint.get('scaler_state_dict'):
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        if use_amp and student_scaler is not None and checkpoint.get('student_scaler_state_dict'):
            student_scaler.load_state_dict(checkpoint['student_scaler_state_dict'])
        if bottleneck is not None and checkpoint.get('bottleneck_state_dict') is not None:
            bottleneck.load_state_dict(checkpoint['bottleneck_state_dict'])
            log_msg("--> Resumed VariationalBottleneck weights")
        if student_model is not None:
            if checkpoint.get('student_model_state_dict') is not None:
                student_model.load_state_dict(checkpoint['student_model_state_dict'])
                student_base_lrs = list(student_scheduler.base_lrs)
                student_optimizer.load_state_dict(checkpoint['student_optimizer_state_dict'])
                if extending or checkpoint.get('student_scheduler_state_dict') is None:
                    student_scheduler = _restart_cosine(student_optimizer, student_base_lrs, num_epochs - start_epoch)
                else:
                    student_scheduler.load_state_dict(checkpoint['student_scheduler_state_dict'])
                log_msg("--> Resumed StudentHead weights")
            else:
                log_msg("--> WARNING: --train_student set but checkpoint has no saved student state — student starting from scratch")
        loss_path = os.path.join(runs_dir, f"{run_name}_loss_history.json")
        if os.path.exists(loss_path):
            with open(loss_path) as f:
                loss_history = json.load(f)
        log_msg(f"--> Successfully resumed from epoch {start_epoch + 1}")

    elif not resume and checkpoint_path.exists():
        log_msg("!! WARNING: Checkpoint exists but --resume was not used. !!")
        log_msg("!! This run will OVERWRITE your existing checkpoint. !!")

    log_msg(f"Starting Training")

    compute_start_epoch = start_epoch  # captured before the loop mutates epoch, for the compute-cost summary
    training_start_time = start_compute_tracking()
    # Fixed property of the loaders, not the epoch - computed once here (rather than inside
    # the loop) so it's still defined even if the loop body never runs (e.g. resuming a
    # checkpoint already at num_epochs), since it's read again after the loop for the
    # compute-cost summary.
    n_steps = len(bagged_train_loaders[0]) if bagged_train_loaders is not None else len(train_loader)

    for epoch in range(start_epoch, num_epochs):
        log_msg(f"Starting epoch {epoch+1}...")
        #epoch_task_loss = 0
        #epoch_div_loss = 0
        epoch_task_loss = 0
        epoch_jsd_loss = 0
        epoch_pearson_loss = 0
        epoch_orth_loss = 0
        epoch_kl_loss = 0
        epoch_std_loss = 0
        epoch_student_loss = 0.0
        n_valid_batches = n_steps  # overridden below for the non-bagged path, where batches can be skipped
        student_T = get_temperature(epoch - student_warmup_epochs, temperature_end_epoch - student_warmup_epochs, student_T_start) \
            if (student_model is not None and epoch >= student_warmup_epochs) else None

        decoder_model.train()
        train_phase_start = time.perf_counter()

        if bagged_train_loaders is not None:
            # Each head trains on its own bootstrap-resampled batch this step - no shared
            # input across heads, so no ensemble-mean loss term and no diversity loss (see
            # the assertions above for why both require a shared batch). This is the
            # classical independent-training deep-ensemble recipe: diversity comes from
            # independent init + independent data, not a coordinating loss term.
            # Diagnostic timing (temporary, not gated behind a flag - remove once the earlier
            # >7h-for-one-epoch stall is understood): splits each step into fetch time (the M
            # bagged loaders' next() calls) vs compute time (forward/backward/optimizer.step),
            # summarized once per epoch so a slow run points at a phase instead of a mystery.
            # bag_iters is built explicitly rather than using `for batches in zip(...)`
            # directly so the fetch call itself can be timed in isolation.
            bag_iters = [iter(loader) for loader in bagged_train_loaders]
            step = 0
            fetch_time_sum = 0.0
            compute_time_sum = 0.0
            while True:
                fetch_start = time.time()
                try:
                    batches = [next(it) for it in bag_iters]
                except StopIteration:
                    break
                fetch_time_sum += time.time() - fetch_start

                compute_start = time.time()
                optimizer.zero_grad()
                total_task_loss = 0
                head_tracker.begin_batch()
                for head_idx, (features_m, targets_m) in enumerate(batches):
                    features_m = features_m.to(DEVICE)
                    targets_m = targets_m.to(DEVICE).long()
                    with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                        head_high_res = _to_224(decoder_model.heads[head_idx](features_m))
                        head_loss = criterion(head_high_res, targets_m)
                        total_task_loss += head_loss
                    head_tracker.add_train(head_idx, head_loss)
                head_tracker.commit_batch()
                task_loss = total_task_loss / decoder_model.M

                scaler.scale(task_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(decoder_model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                compute_time_sum += time.time() - compute_start

                epoch_task_loss += task_loss.item()
                step += 1
            log_msg(f"  [bagging timing] epoch {epoch}: avg fetch={fetch_time_sum / step:.2f}s/step, "
                    f"avg compute={compute_time_sum / step:.2f}s/step ({step} steps)")
        else:
            n_valid_batches = 0
            n_skipped_batches = 0
            for batch in train_loader:
                features, targets = batch[0], batch[1]
                optimizer.zero_grad()
                features = features.to(DEVICE)
                targets = targets.to(DEVICE).long()
                if use_head_masks:
                    if fixed_head_masks is not None:
                        head_masks = fixed_head_masks[batch[2].to(DEVICE)].T  # [M, B]
                    else:
                        head_masks = torch.rand(decoder_model.M, features.shape[0], device=DEVICE) < head_mask_prob

                bn_snapshot = _bn_snapshot(decoder_model)
                head_tracker.begin_batch()

                with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                    all_preds, kl_loss, mean_std = _ensemble_forward(decoder_model, features, bottleneck)

                    # FocalLoss is built on F.cross_entropy, which autocast always runs in fp32
                    total_task_loss = 0
                    n_loss_terms = 0
                    head_high_res = None  # still named in the skip-batch `del`s below if every head is masked out
                    for head_idx in range(decoder_model.M):
                        if use_head_masks:
                            sel = head_masks[head_idx]
                            if not sel.any():  # vanishingly rare at p=0.9, batch 32: head simply skips this step
                                continue
                            head_high_res = _to_224(all_preds[head_idx][sel])
                            head_loss = criterion(head_high_res, targets[sel])
                        else:
                            head_high_res = _to_224(all_preds[head_idx])
                            head_loss = criterion(head_high_res, targets)
                        total_task_loss += head_loss
                        head_tracker.add_train(head_idx, head_loss)
                        n_loss_terms += 1

                    if no_mean_logit_loss:
                        mean_logits_low = mean_logits_high = None  # still named in the skip-batch `del`s below
                    else:
                        mean_logits_low = all_preds.mean(dim=0)
                        mean_logits_high = _to_224(mean_logits_low)
                        total_task_loss += criterion(mean_logits_high, targets)
                        n_loss_terms += 1
                    # n_loss_terms is M (+1 with the mean term) unless a head was fully masked out
                    task_loss = total_task_loss / max(n_loss_terms, 1)
                # Diversity losses below are computed outside autocast on fp32 logits - they compare
                # small differences between heads' probabilities, where fp16 rounding would matter.
                all_preds = all_preds.float()

                #div_loss = 0
                #if enforce_diversity:
                    # Various diversity options
                #    div_loss = js_divergence_loss(all_preds)
                    #div_loss = pearson_diversity_loss(all_preds)

                # Make sure that for all diversity options, more loss is a bad thing, as our sign convention below needs to be respected
                # total_loss = task_loss + (lambda_div * div_loss)

                div_loss_jsd = 0.0
                div_loss_pearson = 0.0
                div_loss_orth = 0.0

                if "jsd" in diversity_methods:
                    div_loss_jsd = js_divergence_loss(all_preds)

                if "pearson" in diversity_methods:
                    div_loss_pearson = pearson_diversity_loss(all_preds)

                if "orthogonality" in diversity_methods:
                    div_loss_orth = orthogonality_loss(decoder_model)

                # Make sure that for all diversity options, more loss is a bad thing, as our sign convention below needs to be respected
                total_loss = task_loss \
                    + lam_jsd * div_loss_jsd \
                    + lam_pearson * div_loss_pearson \
                    + lam_orth * div_loss_orth \
                    + lam_kl * kl_loss

                if not torch.isfinite(total_loss):
                    _bn_restore(decoder_model, bn_snapshot)
                    n_skipped_batches += 1
                    # Which of the two failure modes is this: a bad input batch, or weights already
                    # corrupted by an earlier step? The latter can't recover, so stop rather than skip
                    # every remaining batch until walltime.
                    inputs_finite = bool(torch.isfinite(features).all())
                    weights_finite = all(bool(torch.isfinite(p).all()) for p in decoder_model.parameters())
                    log_msg(f"WARNING: non-finite loss at epoch {epoch+1} — task="
                            f"{task_loss.item() if torch.is_tensor(task_loss) else task_loss:.4f}, jsd="
                            f"{div_loss_jsd.item() if torch.is_tensor(div_loss_jsd) else div_loss_jsd:.4f} | "
                            f"inputs finite={inputs_finite}, decoder weights finite={weights_finite}. "
                            f"Skipping this batch's backward/optimizer step and rolling back decoder "
                            f"BatchNorm running stats to their pre-batch snapshot (this is the only "
                            f"state a single bad batch can otherwise permanently corrupt - without --amp "
                            f"there is no GradScaler to protect the weights themselves).")
                    if not weights_finite:
                        raise RuntimeError(f"Decoder weights are non-finite at epoch {epoch+1} - the model "
                                           f"was corrupted by an earlier step, skipping batches cannot recover it.")
                    # Free this batch's autograd graph before the next forward pass - otherwise both
                    # graphs are alive at once and the next batch OOMs (AS3/AS4 FBP extensions, 08/10).
                    del all_preds, kl_loss, mean_std, total_task_loss, task_loss, head_high_res, \
                        mean_logits_low, mean_logits_high, div_loss_jsd, div_loss_pearson, div_loss_orth, total_loss
                    continue

                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)  # clip on the true (unscaled) gradients; covers the bottleneck too (same optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(decoder_model.parameters(), max_norm=1.0)
                if bottleneck is not None:
                    grad_norm = grad_norm + torch.nn.utils.clip_grad_norm_(bottleneck.parameters(), max_norm=1.0)
                # A finite loss can still give inf/NaN gradients; clip_grad_norm_ then scales every
                # gradient by 1/inf and optimizer.step() writes NaN into all weights. With --amp the
                # GradScaler already skips such steps (and needs scaler.update() to run), so only fp32.
                if not use_amp and not torch.isfinite(grad_norm):
                    optimizer.zero_grad()
                    _bn_restore(decoder_model, bn_snapshot)
                    n_skipped_batches += 1
                    log_msg(f"WARNING: non-finite gradient norm at epoch {epoch+1} (loss was finite: "
                            f"{total_loss.item():.4f}). Skipping this optimizer step so the weights stay intact.")
                    del all_preds, kl_loss, mean_std, total_task_loss, task_loss, head_high_res, \
                        mean_logits_low, mean_logits_high, div_loss_jsd, div_loss_pearson, div_loss_orth, total_loss
                    continue
                scaler.step(optimizer)
                scaler.update()

                if student_model is not None and epoch >= student_warmup_epochs:
                    epoch_student_loss += student_step(student_model, student_optimizer, features.detach(), all_preds.detach(),
                                                       temperature=student_T, scaler=student_scaler, use_amp=use_amp)

                epoch_task_loss += task_loss.item() if torch.is_tensor(task_loss) else task_loss
                epoch_jsd_loss += div_loss_jsd.item() if torch.is_tensor(div_loss_jsd) else div_loss_jsd
                epoch_pearson_loss += div_loss_pearson.item() if torch.is_tensor(div_loss_pearson) else div_loss_pearson
                epoch_orth_loss += div_loss_orth.item() if torch.is_tensor(div_loss_orth) else div_loss_orth
                epoch_kl_loss += kl_loss.item() if torch.is_tensor(kl_loss) else kl_loss
                epoch_std_loss += mean_std.item() if torch.is_tensor(mean_std) else mean_std
                n_valid_batches += 1
                head_tracker.commit_batch()  # only batches that actually stepped count towards the per-head means

            if n_skipped_batches > 0:
                log_msg(f"  Epoch {epoch+1}: skipped {n_skipped_batches}/{n_steps} batches this epoch due to non-finite loss.")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_phase_time = time.perf_counter() - train_phase_start
        log_msg(f"Train phase: {train_phase_time:.1f}s | {train_phase_time / max(n_steps, 1):.4f} s/batch ({n_steps} batches)")

        #avg_task = epoch_task_loss / len(train_loader)
        #avg_div = epoch_div_loss / len(train_loader)
        #loss_history["train"].append(avg_task)
        # Divide by n_valid_batches, not the fixed n_steps, so any batches skipped this epoch
        # (non-finite loss guard, non-bagged path only) don't silently dilute the reported average.
        avg_denom = max(n_valid_batches, 1)
        avg_task = epoch_task_loss / avg_denom
        avg_jsd = epoch_jsd_loss / avg_denom
        avg_pearson = epoch_pearson_loss / avg_denom
        avg_orth = epoch_orth_loss / avg_denom
        avg_kl = epoch_kl_loss / avg_denom
        avg_std = epoch_std_loss / avg_denom

        loss_history["train"].append(avg_task)
        if "jsd" in diversity_methods:
            loss_history.setdefault("train_jsd", []).append(avg_jsd)
        if "pearson" in diversity_methods:
            loss_history.setdefault("train_pearson", []).append(avg_pearson)
        if "orthogonality" in diversity_methods:
            loss_history.setdefault("train_orth", []).append(avg_orth)
        if bottleneck is not None:
            loss_history.setdefault("train_kl", []).append(avg_kl)
            loss_history.setdefault("train_bottleneck_std", []).append(avg_std)
        if student_model is not None and epoch >= student_warmup_epochs:
            loss_history.setdefault("student_train", []).append(epoch_student_loss / avg_denom)

        log_msg(f"Epoch [{epoch + 1}/{num_epochs}] - Task: {avg_task:.4f} | JSD: {avg_jsd:.4f} | Pearson: {avg_pearson:.4f} | Orth: {avg_orth:.4f} | KL: {avg_kl:.4f} | BottleneckStd: {avg_std:.4f}")
        if student_model is not None and epoch >= student_warmup_epochs:
            log_msg(f"  Student EnDD train loss: {epoch_student_loss / avg_denom:.4f} | T={student_T:.2f}")

        """
        if val_loader is not None:
            decoder_model.eval()
            val_task_loss = 0
            with torch.no_grad():
                for v_features, v_targets in val_loader:
                    v_features = v_features.to(DEVICE)
                    v_targets = v_targets.to(DEVICE).long()
                    all_preds = decoder_model(v_features)
                    mean_logits_low = all_preds.mean(dim=0)
                    mean_logits_high = _to_224(mean_logits_low)
                    v_loss = criterion(mean_logits_high, v_targets)
                    val_task_loss += v_loss.item()

            avg_val_loss = val_task_loss / len(val_loader)
            loss_history["val"].append(avg_val_loss)
            log_msg(f"Validation Loss: {avg_val_loss:.8f}")
            
            """
        if val_loader is not None:
            decoder_model.eval()
            val_task_loss = 0
            with torch.no_grad():
                for v_features, v_targets in val_loader:
                    v_features = v_features.to(DEVICE)
                    v_targets = v_targets.to(DEVICE).long()
                    with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                        all_preds, _, _ = _ensemble_forward(decoder_model, v_features, bottleneck)

                        total_val_loss = 0
                        val_head_losses = []
                        for head_idx in range(decoder_model.M):
                            head_high = _to_224(all_preds[head_idx])
                            val_head_losses.append(criterion(head_high, v_targets))
                            total_val_loss += val_head_losses[-1]
                        mean_logits_low = all_preds.mean(dim=0)
                        mean_logits_high = _to_224(mean_logits_low)
                        total_val_loss += criterion(mean_logits_high, v_targets)
                        v_loss = total_val_loss / (decoder_model.M + 1)

                    all_preds_224 = all_preds if all_preds.shape[-2:] == (224, 224) else \
                        torch.stack([_to_224(p) for p in all_preds])
                    head_tracker.add_val(val_head_losses, all_preds_224, v_targets)
                    val_task_loss += v_loss.item()
            avg_val_loss = val_task_loss / len(val_loader)

            # Save best model (on validation data) up until this point
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                save_checkpoint({
                    'epoch': epoch + 1,
                    'model_state_dict': decoder_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None,
                }, str(CHECKPOINT_DIR), filename=f"{run_name}_best_model.pth")
                log_msg(f"New best val loss {best_val_loss:.6f} — best model saved")

            loss_history["val"].append(avg_val_loss)
            log_msg(f"Validation Loss: {avg_val_loss:.8f}")

            if student_model is not None and epoch >= student_warmup_epochs:
                avg_student_val = student_val_epoch(student_model, decoder_model, val_loader, temperature=student_T,
                                                     bottleneck=bottleneck, use_amp=use_amp)
                loss_history.setdefault("student_val", []).append(avg_student_val)
                log_msg(f"  Student Val Loss: {avg_student_val:.6f}")
                if avg_student_val < best_student_val_loss:
                    best_student_val_loss = avg_student_val
                    save_checkpoint(
                        {'epoch': epoch + 1, 'model_state_dict': student_model.state_dict()},
                        str(CHECKPOINT_DIR), filename=f"{run_name}_best_student.pth"
                    )
                    log_msg(f"  New best student val loss {best_student_val_loss:.6f} — saved")

        head_tracker.log_epoch(loss_history)  # train_heads / val_heads / val_heads_nll / val_ensemble_nll

        # Stepped before the periodic save so the saved scheduler state matches the saved 'epoch'
        # (previously saved one step behind, so every walltime resume repeated one epoch's lr).
        scheduler.step()
        if student_scheduler is not None:
            student_scheduler.step()

        if (epoch + 1) % save_interval == 0:
            log_msg(f"Periodic save at epoch {epoch + 1}")
            current_state = {
                'epoch': epoch + 1,
                'model_state_dict': decoder_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'lr_schedule_end_epoch': num_epochs,
                'temperature_end_epoch': temperature_end_epoch,
                'best_val_loss': best_val_loss,
                'best_student_val_loss': best_student_val_loss,
                'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None,
                'student_model_state_dict': student_model.state_dict() if student_model is not None else None,
                'student_optimizer_state_dict': student_optimizer.state_dict() if student_optimizer is not None else None,
                'student_scheduler_state_dict': student_scheduler.state_dict() if student_scheduler is not None else None,
                'scaler_state_dict': scaler.state_dict(),
                'student_scaler_state_dict': student_scaler.state_dict() if student_scaler is not None else None,
            }
            save_checkpoint(current_state, str(CHECKPOINT_DIR),
                            filename=f"{run_name}_last_checkpoint.pth")
            loss_path = os.path.join(runs_dir, f"{run_name}_loss_history.json")
            with open(loss_path, "w") as f:
                json.dump(loss_history, f, indent=2)

        # --snapshot_epochs: permanent copy of the weights at the listed epochs (never overwritten), one file that
        # reeval_auroc.py --pipeline fbp scores directly (teacher + student from the same file). Weights only.
        if snapshot_epochs and (epoch + 1) in snapshot_epochs:
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': decoder_model.state_dict(),
                'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None,
                'student_model_state_dict': student_model.state_dict() if student_model is not None else None,
            }, str(CHECKPOINT_DIR), filename=f"{run_name}_ep{epoch + 1}_model.pth")
            log_msg(f"Snapshot saved: {run_name}_ep{epoch + 1}_model.pth")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    final_state = {
        'epoch': num_epochs,
        'model_state_dict': decoder_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'input_dict': input_dict,
        'bottleneck_state_dict': bottleneck.state_dict() if bottleneck is not None else None,
    }
    save_checkpoint(final_state, str(CHECKPOINT_DIR),
                    filename=f"{run_name}_final_model_{timestamp}.pth")
    if student_model is not None:
        save_checkpoint(
            {'epoch': num_epochs, 'model_state_dict': student_model.state_dict()},
            str(CHECKPOINT_DIR), filename=f"{run_name}_final_student_{timestamp}.pth"
        )
    loss_path = os.path.join(runs_dir, f"{run_name}_loss_history.json")
    with open(loss_path, "w") as f:
        json.dump(loss_history, f, indent=2)
    log_msg(f"Final model saved.")

    if flops_profile is not None:
        record_compute_cost(flops_profile, epochs_completed=num_epochs - compute_start_epoch,
                            batches_per_epoch=n_steps, start_time=training_start_time,
                            run_name=run_name)

    log_msg(f"Training completed")
    return decoder_model


# Fn to run instantiation, training, and evaluation (visual and metrics) of decoder ensemble model
def full_decoder_training_run(input_dict, train_loader, val_loader=None, bagged_train_loaders=None):

    log_msg(f"Running full decoder training and evaluation with inputs:\n {input_dict}")

    # Extract inputs
    in_channels = input_dict["in_channels"]
    embed_dim = input_dict["embed_dim"]
    ensemble_size = input_dict["ensemble_size"]
    num_classes = input_dict["num_classes"]
    learning_rate = input_dict["learning_rate"]

    # Instantiate Decoder Ensemble
    log_msg("Instantiating model")
    architecture_variation = input_dict.get("architecture_variation", False)
    this_ensemble = DecoderEnsemble(ensemble_size, in_channels, embed_dim, num_classes,
                                     architecture_variation=architecture_variation)
    # Leaving this in for now as I'm not sure if it is a good idea or not
    #this_ensemble.apply(init_weights)
    this_ensemble.to(DEVICE)
    if architecture_variation:
        log_msg(
            "Per-head architecture variation enabled - "
            f"refine_blocks: {this_ensemble.refine_block_counts}, "
            f"embed_dim: {this_ensemble.head_embed_dims}"
        )

    bottleneck = None
    if input_dict.get("use_variational_bottleneck", False):
        sigma_prior = input_dict.get("sigma_prior", 1.0)
        bottleneck = VariationalBottleneck(channels=in_channels, num_heads=ensemble_size, sigma_prior=sigma_prior)
        bottleneck.to(DEVICE)
        log_msg(f"VariationalBottleneck enabled (sigma_prior={sigma_prior}, lam_kl={input_dict.get('lam_kl', 0.0)})")

    # Training of the Decoder ensemble
    if input_dict.get("hyperparameter_variation", False):
        # Each head gets its own LR/weight_decay (this_ensemble.lr_scales/wd_values, set in
        # DecoderEnsemble) instead of one shared param group - testing whether varying
        # optimizer hyperparameters between heads produces more diverse decoders, analogous
        # to the existing per-head dropout_rates spread.
        param_groups = [
            {
                "params": head.parameters(),
                "lr": learning_rate * this_ensemble.lr_scales[i],
                "weight_decay": this_ensemble.wd_values[i],
            }
            for i, head in enumerate(this_ensemble.heads)
        ]
        if bottleneck is not None:
            param_groups.append({"params": bottleneck.parameters(), "lr": learning_rate, "weight_decay": 0.05})
        optimizer = torch.optim.AdamW(param_groups)
        log_msg(
            "Per-head hyperparameter variation enabled - "
            f"lr: {[f'{learning_rate * s:.2e}' for s in this_ensemble.lr_scales]}, "
            f"weight_decay: {[f'{w:.3f}' for w in this_ensemble.wd_values]}"
        )
    else:
        trainable_params = list(this_ensemble.parameters())
        if bottleneck is not None:
            trainable_params += list(bottleneck.parameters())
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.05)

    use_focal = input_dict.get("use_focal_loss", False)
    use_dice  = input_dict.get("use_dice_loss", False)
    if use_focal:
        gamma = input_dict.get("focal_gamma", 2.0)
        criterion = FocalLoss(gamma=gamma, ignore_index=0)
        log_msg(f"Using Focal Loss (gamma={gamma})")
    elif use_dice:
        criterion = DiceLoss(ignore_index=0)
        log_msg("Using Dice Loss")
    else:
        # Plain (unweighted) cross-entropy, as before 15/06. The class-weighted variant that replaced it then
        # (log-damped inverse frequency, capped at 10) is still available via compute_class_weights in utils/misc.py.
        criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore index 0: pixels not labelled by humans
        log_msg("Using plain (unweighted) Cross-Entropy Loss")

    student_model = None
    student_optimizer = None
    student_scheduler = None
    if input_dict.get("train_student", False):
        student_model = StudentHead(in_channels, embed_dim, num_classes)
        student_model.to(DEVICE)
        student_optimizer = torch.optim.AdamW(student_model.parameters(), lr=learning_rate, weight_decay=0.05)
        student_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            student_optimizer, T_max=input_dict["num_epochs"], eta_min=1e-6
        )
        log_msg("StudentHead instantiated for parallel AS4 training")

    flops_profile = ensure_flops_profile(
        config={
            "dataset": "fbp",
            "encoder_type": "frozen",
            "n_unfrozen_blocks": None,
            "ensemble_size": input_dict["ensemble_size"],
            "decoder_embed_dim": input_dict["decoder_embed_dim"],
            "num_classes": input_dict["num_classes"],
            "in_channels": None,
            "batch_size": input_dict["batch_size"],
            "include_student": input_dict.get("train_student", False),
            "diversity_methods": input_dict.get("diversity_methods", []),
            "architecture_variation": architecture_variation,
        },
        decoder=this_ensemble,
        student=student_model,
    )

    # Train
    trained_decoder_model = train_model(
        this_ensemble, train_loader, val_loader, criterion, optimizer, input_dict,
        student_model=student_model, student_optimizer=student_optimizer, student_scheduler=student_scheduler,
        flops_profile=flops_profile, bottleneck=bottleneck, bagged_train_loaders=bagged_train_loaders
    )

    return trained_decoder_model, student_model, bottleneck

