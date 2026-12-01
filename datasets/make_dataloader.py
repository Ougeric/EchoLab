from pathlib import Path

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset
from .dr import Dr


def source_target_train_collate_fn(batch):
    s_imgs, t_imgs, s_labels, t_labels, camids, viewids, s_paths, t_paths, s_idx, t_idx = zip(*batch)
    return (
        (torch.stack(s_imgs), torch.stack(t_imgs)),
        (torch.tensor(s_labels), torch.tensor(t_labels)),
        torch.tensor(camids), torch.tensor(viewids),
        (s_paths, t_paths), (torch.tensor(s_idx), torch.tensor(t_idx)),
    )


def make_dataloader(cfg):
    """Pair each target image with its saliency map, as in generate_new_dataset."""
    source = Dr(cfg.DATASETS.ROOT_TRAIN_DIR).train
    target = Dr(cfg.DATASETS.ROOT_TRAIN_DIR2).train
    if len(source) != len(target):
        raise ValueError("Image and saliency manifests must have the same length")
    pairs = []
    for t_path, label, _, _, idx in target:
        s_path, _, camid, viewid, s_idx = source[idx]
        if Path(s_path).stem != Path(t_path).stem or s_idx != idx:
            raise ValueError("Image/saliency index mismatch at row {}".format(idx))
        pairs.append(((s_path, t_path), (label, label), camid, viewid, (idx, idx)))
    # The released loop samples crops/flips separately for map and image.
    transform = T.Compose([
        T.Resize((256, 256)), T.RandomCrop((224, 224)), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return DataLoader(
        ImageDataset(pairs, transform), batch_size=cfg.SOLVER.IMS_PER_BATCH,
        shuffle=True, drop_last=False, num_workers=cfg.DATALOADER.NUM_WORKERS,
        collate_fn=source_target_train_collate_fn, pin_memory=True,
        persistent_workers=cfg.DATALOADER.NUM_WORKERS > 0,
    )
