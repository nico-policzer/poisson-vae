from src.constants import DEFAULT_BEHAVIOUR_DIMS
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
        decoder_num_layers: int, 
        encoder_num_layers: int,
    ) -> None:

        super().__init__()
        self.save_hyperparameters()
        self.kwargs = (
            {"num_workers": self.hparams.num_workers, "pin_memory": True}
            if self.hparams.if_cuda
            else {}
        )

        self.poisson_loss = nn.PoissonNLLLoss(log_input=False)
        self.kl_loss = None # TODO
        
        self.model = PoissonVAE(
            num_neurons=num_neurons,
            encoder_num_layers=encoder_num_layers,
            decoder_num_layers=decoder_num_layers,
            latent_dim=latent_dim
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
        # TODO: return train loss
        train_loss += losses["p_nll"] 

        self.log(
            "train_loss",
            train_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )

        return train_loss

    def step(self, batch, compute_bps=False):
        losses = {}

        rate_preds, mu, var = self.model(batch['spikes'])
        
        # TODO: kl diveregence of mu and var with p(z) = N(O, I)
        # TODO: poisson NLL of batch['spikes'] with rate_preds
        
        # TODO: actually code the poisson loss myself for lols
        losses['p_nll'] =  self.poisson_loss(rate_preds, batch['spikes'])
        return losses

    def validation_step(self, batch, batch_idx):
        losses = self.step(batch)
        val_loss = 0
        val_loss += losses["p_nll"] 
        # TODO: return val loss
        self.log(
            "val_loss",
            val_loss,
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
