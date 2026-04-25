import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl

from ..models.PoissonVAE import PoissonVAE
from sklearn.metrics import r2_score

class PoissonVAEModule(pl.LightningModule):
    def __init__(
        self,
        num_neurons: int,
        latent_dim: int,
        num_workers: int,
        lr: float,
        if_cuda: bool,
        gamma: float,
        weight_decay: float,
        lr_schedule: list,
        beta: float,
        decoder_num_layers: int, 
        encoder_num_layers: int,
        hidden_size: int,
        linear: bool,
        lambda_fb: float,
    ) -> None:

        super().__init__()
        self.save_hyperparameters()
        self.kwargs = (
            {"num_workers": self.hparams.num_workers, "pin_memory": True}
            if self.hparams.if_cuda
            else {}
        )
        
        self.lambda_fb = lambda_fb
        self.latent_dim = latent_dim

        self.poisson_loss = nn.PoissonNLLLoss(log_input=False)
        self.beta = beta
        self.num_neurons = num_neurons
        self.model = PoissonVAE(
            num_neurons=num_neurons,
            encoder_num_layers=encoder_num_layers,
            decoder_num_layers=decoder_num_layers,
            latent_dim=latent_dim,
            hidden_size=hidden_size,
            linear=linear
        )

    @staticmethod
    def bits_per_spike(pred_rates, spikes):
        eps = 1e-8
        pred_rates = pred_rates.detach().clamp_min(eps)
        spikes = spikes.detach()
        null_rates = spikes.mean(dim=0, keepdim=True).clamp_min(eps)
        loglik_model = (spikes * torch.log(pred_rates) - pred_rates).sum()
        loglik_null = (spikes * torch.log(null_rates) - null_rates).sum()
        denom = spikes.sum().clamp_min(eps)
        return (loglik_model - loglik_null) / (denom * torch.log(torch.tensor(2.0, device=pred_rates.device)))

    def training_step(self, batch, batch_idx):
        losses = self.step(batch)
        train_loss = 0
        train_loss += losses["p_nll"] 
        train_loss += self.beta * losses['kl']

        self.log(
            "train_loss",
            train_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        
        self.log(
            "p_nll_train",
            losses['p_nll'],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        self.log(
            "kl_train",
            losses['kl'],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        
        self.log(
            "bps_train",
            losses['bps'],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        

        return train_loss

    def step(self, batch, compute_bps=False):
        losses = {}

        rate_preds, mu, logvar = self.model(batch['spikes'])
        
        losses['p_nll'] =  self.poisson_loss(rate_preds, batch['spikes'])
        
        losses['bps'] = self.bits_per_spike(rate_preds, batch['spikes'])
        
        kl_per_dim = 0.5 * (mu**2 + torch.exp(logvar) - logvar - 1)
        
        kl_free_bits = torch.maximum(kl_per_dim.mean(0), torch.tensor(self.lambda_fb))
        
        kl = kl_free_bits.sum()
        losses['kl'] = kl
        return losses

    def validation_step(self, batch, batch_idx):
        losses = self.step(batch)
        val_loss = 0
        val_loss += losses["p_nll"] 
        val_loss += self.beta * losses['kl']
        self.log(
            "val_loss",
            val_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        self.log(
            "p_nll_val",
            losses['p_nll'],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=False,
        )
        self.log(
            "kl_val",
            losses['kl'],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        
        self.log(
            "bps_val",
            losses['bps'],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        return val_loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=self.hparams.lr_schedule, gamma=self.hparams.gamma
        )
        return [optimizer], [scheduler]
