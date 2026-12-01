"""Minimal single-GPU entry point for the released one-pass GUES protocol."""
import argparse
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch

from config import cfg as defaults
from convnets import Encoder_Conv_VAE_CELEBA, Decoder_Conv_AE_CELEBA
from datasets import make_dataloader
from model import make_model
from processor import do_train_uda
from solver import create_scheduler
from utils.logger import setup_logger
from utils.experiment import prepare_output_directory, write_run_metadata
from vae_model import VAE

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # Match the released settings for reproduction.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def load_config(config_file, opts):
    cfg = defaults.clone()
    if config_file:
        path = Path(config_file)
        cfg.merge_from_file(str(path if path.is_absolute() else ROOT / path))
    opts = list(opts)
    for index in range(0, len(opts) - 1, 2):
        if opts[index] == "MODEL.DEVICE_ID" and opts[index + 1].isdigit():
            opts[index + 1] = repr(opts[index + 1])
    cfg.merge_from_list(opts)
    for node, key in ((cfg.MODEL, "PRETRAIN_PATH"),
                      (cfg.DATASETS, "ROOT_TRAIN_DIR"),
                      (cfg.DATASETS, "ROOT_TRAIN_DIR2"), (cfg, "OUTPUT_DIR")):
        if node[key]:
            node[key] = str((ROOT / node[key]).resolve())
    if cfg.SOLVER.MAX_EPOCHS != 1:
        raise ValueError("Released GUES performs one online pass; MAX_EPOCHS must be 1")
    if cfg.MODEL.NUM_CLASSES != 5:
        raise ValueError("The provided DR checkpoints have five source classes")
    if cfg.SOLVER.IMS_PER_BATCH < 1 or cfg.DATALOADER.NUM_WORKERS < 0:
        raise ValueError("Batch size must be positive and num_workers nonnegative")
    if cfg.SOLVER.LOG_PERIOD < 1:
        raise ValueError("LOG_PERIOD must be positive")
    if not math.isfinite(cfg.FREQUENCY.PHASE_WEIGHT) or cfg.FREQUENCY.PHASE_WEIGHT < 0:
        raise ValueError("FREQUENCY.PHASE_WEIGHT must be finite and nonnegative")
    if not math.isfinite(cfg.FREQUENCY.EPS) or cfg.FREQUENCY.EPS <= 0:
        raise ValueError("FREQUENCY.EPS must be finite and positive")
    floor = cfg.FREQUENCY.MIN_RELATIVE_AMPLITUDE
    if not math.isfinite(floor) or not 0 <= floor < 1:
        raise ValueError("FREQUENCY.MIN_RELATIVE_AMPLITUDE must be in [0, 1)")
    if cfg.FREQUENCY.FFT_DEVICE not in {"auto", "cpu", "cuda"}:
        raise ValueError("FREQUENCY.FFT_DEVICE must be auto, cpu or cuda")
    if not cfg.MODEL.PRETRAIN_PATH or not Path(cfg.MODEL.PRETRAIN_PATH).is_file():
        raise FileNotFoundError("A source checkpoint is required: " + cfg.MODEL.PRETRAIN_PATH)
    cfg.freeze()
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_file", default="configs/uda_gdrbench_B.yml")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Override KEY VALUE pairs")
    args = parser.parse_args()
    cfg = load_config(args.config_file, args.opts)
    # Select the physical GPU before any CUDA initialization.
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.MODEL.DEVICE_ID
    if not torch.cuda.is_available():
        raise RuntimeError("GUES reproduction requires CUDA; use the original GUES environment")
    torch.set_num_threads(4)
    set_seed(cfg.SOLVER.SEED)
    out = prepare_output_directory(cfg.OUTPUT_DIR)
    logger = setup_logger("reid_baseline", str(out), if_train=True)
    (out / "config.yml").write_text(cfg.dump())
    write_run_metadata(cfg, ROOT, out)
    logger.info("Config:\n%s", cfg)
    train_loader = make_dataloader(cfg)
    # Construction order matters for the seeded initialization.
    vae = VAE(Encoder_Conv_VAE_CELEBA(latent_dim=10),
              Decoder_Conv_AE_CELEBA(latent_dim=10).cuda()).cuda()
    model = make_model(cfg).cuda().eval().requires_grad_(False)
    # Original train_gues.py uses SGD, regardless of its legacy OPTIMIZER_NAME.
    optimizer = torch.optim.SGD(vae.parameters(), cfg.SOLVER.BASE_LR,
                                momentum=0.9, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    scheduler = create_scheduler(cfg, optimizer)
    result = do_train_uda(cfg, model, vae, train_loader, optimizer, scheduler)
    np.savez_compressed(str(out / "predictions.npz"),
                        logits=result.pop("logits"), labels=result.pop("labels"),
                        indices=result.pop("indices"))
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Results saved to %s", out)


if __name__ == "__main__":
    main()
