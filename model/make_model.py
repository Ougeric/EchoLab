import torch
from torch import nn

from .backbones.vit_pytorch_uda import uda_vit_base_patch16_224_TransReID


class GUESClassifier(nn.Module):
    """The released ViT/BN/softmax classifier, frozen during GUES adaptation."""

    def __init__(self, cfg, num_classes):
        super().__init__()
        self.base = uda_vit_base_patch16_224_TransReID(
            img_size=(224, 224), stride_size=cfg.MODEL.STRIDE_SIZE,
            aie_xishu=cfg.MODEL.AIE_COE, drop_path_rate=cfg.MODEL.DROP_PATH,
            block_pattern="3_branches",
        )
        # Preserve construction order and initialization draws from GUES.
        self.classifier = nn.Linear(768, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        self.bottleneck = nn.BatchNorm1d(768)
        self.bottleneck.bias.requires_grad_(False)
        nn.init.constant_(self.bottleneck.weight, 1.0)
        nn.init.constant_(self.bottleneck.bias, 0.0)
        if cfg.MODEL.PRETRAIN_PATH:
            state = torch.load(cfg.MODEL.PRETRAIN_PATH, map_location="cpu")
            self.load_state_dict({key.replace("module.", ""): value for key, value in state.items()}, strict=True)

    def forward(self, x):
        _, target_feature, _, _ = self.base(x, x, inference_target_only=True)
        return self.classifier(self.bottleneck(target_feature))


def make_model(cfg, num_class=None):
    return GUESClassifier(cfg, cfg.MODEL.NUM_CLASSES if num_class is None else num_class)
