import logging

import torch
from torch.cuda import amp
from sklearn.metrics import accuracy_score, cohen_kappa_score

from losses import phase_consistency_loss, resolve_fft_device
from utils.meter import AverageMeter


def do_train_uda(cfg, model, vae_model, train_loader, optimizer, scheduler):
    """Update VAE once per batch, then score that batch with the frozen source."""
    logger = logging.getLogger("reid_baseline.train")
    mse_meter, kl_meter = AverageMeter(), AverageMeter()
    phase_meter = AverageMeter()
    phase_weight = cfg.FREQUENCY.PHASE_WEIGHT
    if phase_weight > 0:
        logger.info("Phase FFT device: %s", resolve_fft_device("cuda", cfg.FREQUENCY.FFT_DEVICE))
    scheduler.step(1)
    model.eval()
    vae_model.eval()
    outputs, labels, indices = [], [], []

    # The original unused vp_bank consumed CPU RNG *before* sampler/worker seeds.
    # Keep that draw for exact reproduction, but discard it without a GPU copy.
    torch.randn(len(train_loader.dataset), 3, 224, 224)

    for step, (images, targets, _, _, _, batch_indices) in enumerate(train_loader, 1):
        vae_model.train()
        saliency, target = images[0].cuda(), images[1].cuda()
        with amp.autocast(enabled=True):
            _, recon_loss, kld, mixed, _ = vae_model(target, saliency)
            loss_mse = cfg.SOLVER.PAR * recon_loss
            loss_kl = cfg.SOLVER.PAR_KL * kld
            loss = loss_mse + loss_kl
        if phase_weight > 0:
            phase_loss = phase_consistency_loss(
                mixed, target, eps=cfg.FREQUENCY.EPS,
                min_relative_amplitude=cfg.FREQUENCY.MIN_RELATIVE_AMPLITUDE,
                fft_device=cfg.FREQUENCY.FFT_DEVICE,
            )
            loss = loss + phase_weight * phase_loss
            phase_meter.update(phase_loss.item(), target.shape[0])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae_model.parameters(), 20000)
        optimizer.step()

        # Keep train mode here: the original inference also updates VAE BN stats
        # and draws a fresh latent sample. Source classifier stays in eval mode.
        with torch.no_grad():
            adapted = vae_model(target, target, cal_loss=False)
            outputs.append(model(adapted).cpu())
        labels.append(targets[0].cpu())
        indices.append(batch_indices[1].cpu())
        mse_meter.update(loss_mse.item(), target.shape[0])
        kl_meter.update(loss_kl.item(), target.shape[0])
        if step % cfg.SOLVER.LOG_PERIOD == 0 or step == len(train_loader):
            logger.info("Iteration[%d/%d] MSE: %.3f KL: %.3f LR: %.2e",
                        step, len(train_loader), mse_meter.avg, kl_meter.avg,
                        optimizer.param_groups[0]["lr"])
            if phase_weight > 0:
                logger.info("Phase raw: %.8f weighted: %.8f weight: %.6g",
                            phase_meter.avg, phase_weight * phase_meter.avg, phase_weight)

    logits = torch.cat(outputs).numpy()
    labels = torch.cat(labels).numpy()
    predictions = logits.argmax(1)
    acc = accuracy_score(labels, predictions)
    qwk = cohen_kappa_score(labels, predictions, weights="quadratic")
    logger.info("Samples: %d ACC: %.8f QWK: %.8f", len(labels), acc, qwk)
    result = {"ACC": float(acc), "QWK": float(qwk), "AVG": float((acc + qwk) / 2),
            "samples": len(labels), "batches": len(train_loader),
            "seed": cfg.SOLVER.SEED, "logits": logits, "labels": labels,
            "indices": torch.cat(indices).numpy()}
    if phase_weight > 0:
        result["phase_loss"] = float(phase_meter.avg)
        result["phase_weight"] = float(phase_weight)
    return result
