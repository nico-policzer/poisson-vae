import numpy as np

import torch
from torch import nn
from tqdm import tqdm


class MLPDecoder(torch.nn.Module):
    def __init__(
        self,
        latent_dim,
        num_neurons,
        num_layers,
        hidden_size,
        linear,
      ):
      super().__init__()
      # decoder_dims = list(
      #     np.linspace(latent_dim, num_neurons, num_layers, dtype=int)
      # )
      if linear is True:
        self.encoder = nn.Linear(latent_dim, num_neurons)
      else:
        decoder_dims = list(np.full(num_layers, hidden_size))
        decoder_dims[0] = latent_dim
        decoder_dims[-1] = num_neurons

        self.encoder = MLP(decoder_dims)

    def forward(self, x):
      return self.encoder(x)

class MLP(torch.nn.Module):
  def __init__(self, dims):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = nn.ReLU()
        # Build layers based on dimensions list
        # Example: [4, 64, 32, 2] -> 4 in, 64-32 hidden, 2 out
        for i in range(len(dims) - 1):
            self.layers.append(nn.Linear(dims[i], dims[i+1]))
        
  def forward(self, x):
      x = x
      for i, layer in enumerate(self.layers):
        x = layer(x)
        # Apply activation to all but the last layer
        if i < len(self.layers) - 1:
            x = self.activation(x)
      return x

class MLPEncoder(torch.nn.Module):
    def __init__(
        self,
        latent_dim,
        num_neurons,
        num_layers,
        hidden_size,
        linear,
    ):
      super().__init__()
      if linear is True:
        self.encoder = nn.Linear(num_neurons, latent_dim)
      else:
        encoder_dims = list(np.full(num_layers, hidden_size))
        encoder_dims[0] = num_neurons
        encoder_dims[-1] = latent_dim
        self.encoder = MLP(encoder_dims)
        
    def forward(self, x):
      return self.encoder(x)
    
class VAEEncoder(torch.nn.Module):
  def __init__(
        self,
        latent_dim,
        num_neurons,
        num_layers,
        hidden_size,
        linear,
    ):
      super().__init__()
      
      self.encoder = MLPEncoder(latent_dim, num_neurons, num_layers, hidden_size, linear)
      self.linear_mu = nn.Linear(latent_dim, latent_dim)
      self.linear_var = nn.Linear(latent_dim, latent_dim)
    
      
  def forward(self, x):
    h = self.encoder(x)
    return self.linear_mu(h), self.linear_var(h)

class PoissonVAE(nn.Module):
    def __init__(
        self,
        encoder_num_layers: int,
        num_neurons: int,
        decoder_num_layers: int,
        latent_dim: int,
        hidden_size: int,
        linear: bool,
    ) -> None:
        super().__init__()
        self.encoder_num_layers = encoder_num_layers 
        self.decoder_num_layers = decoder_num_layers 
        self.num_neurons = num_neurons
        self.latent_dim = latent_dim
        
        # init encoder and decoder
        self.encoder = VAEEncoder(latent_dim, num_neurons, encoder_num_layers, hidden_size, linear)
        self.decoder = MLPDecoder(latent_dim, num_neurons, decoder_num_layers, hidden_size, linear)
        self.soft_plus = torch.nn.Softplus()

    def forward(self, batch):
      mu, logvar = self.encoder(batch)
      e = torch.normal(torch.zeros_like(mu), torch.ones_like(logvar))
      # draw e from N(O, I)
      z = mu + (torch.exp(0.5 * logvar) * e)
      rate_preds = self.soft_plus(self.decoder(z))
      return rate_preds, mu, logvar
    
    def sample_z(self, batch):
      mu, logvar = self.encoder(batch)
      e = torch.normal(torch.zeros_like(mu), torch.ones_like(logvar))
      # draw e from N(O, I)
      z = mu + (torch.exp(0.5 * logvar) * e)
      return z
    
    def forward_deter(self, batch):
      mu, logvar = self.encoder(batch)
      z = mu
      rate_preds = self.soft_plus(self.decoder(z))
      return rate_preds, mu, logvar
      
      