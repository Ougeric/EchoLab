import torch
import torch.nn.functional as F


class VAE(torch.nn.Module):
    def __init__(self, encoder, decoder, reconstruction_loss="mse"):
        super().__init__()
        if reconstruction_loss != "mse":
            raise ValueError("The extracted GUES path uses MSE reconstruction")
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x, x2=None, cal_loss=True):
        encoded = self.encoder(x)
        mu, log_var = encoded.embedding, encoded.log_covariance
        log_var = log_var + 1e-5
        std = torch.exp(0.5 * log_var + 1e-5)
        z = mu + torch.randn_like(std) * std
        recon_x = self.decoder(z)["reconstruction"]
        mixed = 0.2 * recon_x + 0.8 * x
        if not cal_loss:
            return mixed
        loss, recon_loss, kld = self.loss_function(mixed, x2, mu, log_var)
        return loss, recon_loss, kld, mixed, recon_x

    @staticmethod
    def loss_function(recon_x, x, mu, log_var):
        recon_loss = 0.5 * F.mse_loss(
            recon_x.reshape(x.shape[0], -1), x.reshape(x.shape[0], -1),
            reduction="none",
        ).sum(dim=-1)
        kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
        return (recon_loss + kld).mean(dim=0), recon_loss.mean(dim=0), kld.mean(dim=0)
