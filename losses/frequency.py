"""Soft Fourier phase preservation for ImageNet-normalized RGB images.

This is a structure regularizer, not an amplitude alignment objective or a
guarantee that lesions remain unchanged. Amplitude changes can still blur detail.
"""
import math

import torch
from torch.cuda import amp


def resolve_fft_device(input_device, fft_device="auto"):
    """Keep legacy cuFFT off Ada GPUs; CPU copies retain autograd to the VAE."""
    device = torch.device(input_device)
    if fft_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("FFT device must be auto, cpu or cuda")
    if fft_device == "cpu" or (fft_device == "auto" and device.type == "cpu"):
        return torch.device("cpu")
    if device.type != "cuda":
        raise ValueError("CUDA FFT requires CUDA input tensors")
    if fft_device == "auto":
        cuda_version = tuple(int(v) for v in torch.version.cuda.split(".")[:2])
        if cuda_version < (11, 8) and torch.cuda.get_device_capability(device) >= (8, 9):
            return torch.device("cpu")
    return device


def phase_consistency_loss(generated, reference, eps=1e-6,
                           min_relative_amplitude=1e-3, fft_device="auto"):
    """Mean circular phase distance on reliable non-DC reference frequencies.

    Inputs are matching Bx3xHxW tensors using ImageNet mean/std. The reference
    branch is detached. Binary weights depend only on its non-DC amplitude:
    A_ref > max(eps, min_relative_amplitude * max_non_DC(A_ref)).
    Each sample/channel is averaged over its valid bins, then over B and C.
    A flat reference contributes zero. Full fft2 avoids one-sided bin weighting.

    Using normalized complex inner products avoids angle wrapping and angle(0).
    Generated magnitudes are floored, rather than masked, so shrinking generated
    amplitudes cannot remove frequencies from supervision. At a zero generated
    coefficient the guarded distance is 1. No clipping of RGB pixels is applied.
    """
    if generated.shape != reference.shape or generated.ndim != 4 or generated.shape[1] != 3:
        raise ValueError("Phase loss expects matching Bx3xHxW RGB tensors")
    if generated.device != reference.device:
        raise ValueError("Generated and reference tensors must share a device")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Phase epsilon must be finite and positive")
    if not math.isfinite(min_relative_amplitude) or not 0 <= min_relative_amplitude < 1:
        raise ValueError("Relative amplitude floor must be finite and in [0, 1)")
    compute_device = resolve_fft_device(generated.device, fft_device)

    # cuFFT half precision requires power-of-two dimensions; GUES uses 224x224.
    # float() is differentiable, including when the VAE forward used AMP.
    with amp.autocast(enabled=False):
        mean = torch.tensor([0.485, 0.456, 0.406], device=compute_device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=compute_device).view(1, 3, 1, 1)
        spectrum = torch.fft.fft2(generated.to(device=compute_device, dtype=torch.float32) * std + mean,
                                  norm="ortho")
        with torch.no_grad():
            ref_spectrum = torch.fft.fft2(reference.detach().to(device=compute_device, dtype=torch.float32)
                                         * std + mean, norm="ortho")
            amplitude = ref_spectrum.abs()
            non_dc_amplitude = amplitude.clone()
            non_dc_amplitude[..., 0, 0] = 0
            threshold = (non_dc_amplitude.amax(dim=(-2, -1), keepdim=True)
                         * min_relative_amplitude).clamp_min(eps)
            weights = (amplitude > threshold).to(torch.float32)
            weights[..., 0, 0] = 0
            ref_direction = ref_spectrum / amplitude.clamp_min(eps)
        direction = spectrum / spectrum.abs().clamp_min(eps)
        cosine = (direction * ref_direction.conj()).real.clamp(-1, 1)
        distance = (1 - cosine) * weights
        per_channel = distance.sum(dim=(-2, -1)) / weights.sum(dim=(-2, -1)).clamp_min(1)
        return per_channel.mean().to(generated.device)
