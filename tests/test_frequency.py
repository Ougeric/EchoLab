"""Scientific invariants and numerical failure cases for the phase regularizer."""
import math
import unittest

import torch

from losses import phase_consistency_loss


def normalize(rgb):
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (rgb - mean) / std


class PhaseConsistencyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_num_threads(2)
        self.rgb = torch.rand(2, 3, 32, 40)

    def test_identity_gain_and_offset_preserve_non_dc_phase(self):
        reference = normalize(self.rgb)
        for rgb in (self.rgb, self.rgb * 0.7, self.rgb + 0.15):
            self.assertLess(phase_consistency_loss(normalize(rgb), reference).item(), 2e-6)

    def test_translation_is_detected_and_gradient_reaches_generated_only(self):
        reference = normalize(self.rgb).requires_grad_()
        generated = normalize(torch.roll(self.rgb, shifts=3, dims=-1)).requires_grad_()
        loss = phase_consistency_loss(generated, reference)
        self.assertGreater(loss.item(), 0.1)
        loss.backward()
        self.assertIsNone(reference.grad)
        self.assertTrue(torch.isfinite(generated.grad).all())
        self.assertGreater(generated.grad.abs().sum().item(), 0)

    def test_phase_wrap_uses_short_circular_distance(self):
        # These sinusoid phases straddle +/- pi but differ by only 0.02 radians.
        t = torch.arange(64).float() * (2 * torch.pi / 64)
        a = (0.5 + 0.2 * torch.cos(t + torch.pi - 0.01)).view(1, 1, 1, 64).expand(1, 3, 8, 64)
        b = (0.5 + 0.2 * torch.cos(t - torch.pi + 0.01)).view(1, 1, 1, 64).expand_as(a)
        loss = phase_consistency_loss(normalize(a), normalize(b))
        self.assertAlmostEqual(loss.item(), 1 - math.cos(0.02), delta=2e-6)

    def test_flat_reference_and_zero_generated_coefficients_are_finite(self):
        flat = normalize(torch.full_like(self.rgb, 0.5))
        generated = normalize(self.rgb).requires_grad_()
        loss = phase_consistency_loss(generated, flat)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(generated.grad).all())
        zeros = normalize(torch.zeros_like(self.rgb)).requires_grad_()
        loss = phase_consistency_loss(zeros, normalize(self.rgb))
        self.assertGreater(loss.item(), 0.9)
        loss.backward()
        self.assertTrue(torch.isfinite(zeros.grad).all())

    def test_blur_counterexample_phase_alone_does_not_protect_detail(self):
        # Positive spectral attenuation changes amplitude but preserves phase.
        fy = torch.fft.fftfreq(32).view(32, 1)
        fx = torch.fft.fftfreq(40).view(1, 40)
        attenuation = torch.exp(-10 * (fx.square() + fy.square()))
        blurred = torch.fft.ifft2(torch.fft.fft2(self.rgb) * attenuation).real
        self.assertGreater((blurred - self.rgb).abs().mean().item(), 0.05)
        self.assertLess(phase_consistency_loss(normalize(blurred), normalize(self.rgb)).item(), 2e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_amp_non_power_of_two_forward_and_backward(self):
        reference = normalize(torch.rand(2, 3, 224, 224, device="cuda"))
        generated = (reference + 0.02 * torch.randn_like(reference)).half().detach().requires_grad_()
        with torch.cuda.amp.autocast():
            loss = phase_consistency_loss(generated, reference)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(loss.device, generated.device)
        loss.backward()
        self.assertTrue(torch.isfinite(generated.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cpu_fft_transfer_keeps_cuda_gradient(self):
        reference = normalize(self.rgb)
        source = normalize(torch.roll(self.rgb, shifts=2, dims=-1))
        cpu_generated = source.clone().requires_grad_()
        gpu_generated = source.cuda().requires_grad_()
        cpu_loss = phase_consistency_loss(cpu_generated, reference, fft_device="cpu")
        gpu_loss = phase_consistency_loss(gpu_generated, reference.cuda(), fft_device="cpu")
        cpu_loss.backward()
        gpu_loss.backward()
        torch.testing.assert_close(cpu_loss, gpu_loss.cpu())
        torch.testing.assert_close(cpu_generated.grad, gpu_generated.grad.cpu())


if __name__ == "__main__":
    unittest.main()
