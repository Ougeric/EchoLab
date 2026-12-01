"""Only settings used by the extracted, single-GPU GUES adaptation path."""
from yacs.config import CfgNode as CN

_C = CN()
_C.MODEL = CN()
_C.MODEL.DEVICE_ID = "0"
_C.MODEL.PRETRAIN_PATH = "../GUES/logs/pretrain/deit_base/dr/ddr/transformer_best_model.pth"
_C.MODEL.NUM_CLASSES = 5
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.STRIDE_SIZE = [16, 16]
_C.MODEL.AIE_COE = 1.5

_C.DATASETS = CN()
_C.DATASETS.ROOT_TRAIN_DIR = "../GUES/data/Dr/GDRBench_B_20261117/aptos_saliency_list.txt"
_C.DATASETS.ROOT_TRAIN_DIR2 = "../GUES/data/Dr/GDRBench_B_20261117/aptos_list.txt"
_C.DATALOADER = CN()
_C.DATALOADER.NUM_WORKERS = 4

_C.SOLVER = CN()
_C.SOLVER.SEED = 1234
_C.SOLVER.BASE_LR = 1e-5
_C.SOLVER.WEIGHT_DECAY = 0.0
_C.SOLVER.IMS_PER_BATCH = 64
_C.SOLVER.PAR = 0.0001
_C.SOLVER.PAR_KL = 1.0
_C.SOLVER.MAX_EPOCHS = 1
_C.SOLVER.WARMUP_EPOCHS = 8
_C.SOLVER.LOG_PERIOD = 10

_C.FREQUENCY = CN()
# Zero bypasses FFT and leaves the released training path unchanged.
_C.FREQUENCY.PHASE_WEIGHT = 0.0
_C.FREQUENCY.EPS = 1e-6
_C.FREQUENCY.MIN_RELATIVE_AMPLITUDE = 1e-3
# Legacy CUDA 11.7 cuFFT fails on RTX 4090. Auto uses differentiable CPU FFT
# only on affected GPUs; the VAE and classifier still run on the GPU.
_C.FREQUENCY.FFT_DEVICE = "auto"
_C.OUTPUT_DIR = "outputs/ddr2aptos/seed1234"
