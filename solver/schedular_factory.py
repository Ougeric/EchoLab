from .cosine_lr import CosineLRScheduler


def create_scheduler(cfg, optimizer):
    return CosineLRScheduler(
        optimizer, t_initial=cfg.SOLVER.MAX_EPOCHS,
        lr_min=0.002 * cfg.SOLVER.BASE_LR, t_mul=1.0, decay_rate=0.1,
        warmup_lr_init=0.01 * cfg.SOLVER.BASE_LR,
        warmup_t=cfg.SOLVER.WARMUP_EPOCHS, cycle_limit=1, t_in_epochs=True,
        noise_range_t=None, noise_pct=0.67, noise_std=1.0, noise_seed=42,
    )
