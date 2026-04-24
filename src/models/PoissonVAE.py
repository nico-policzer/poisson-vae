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
      ):
      super().__init__()
      decoder_dims = list(
          np.linspace(latent_dim, num_neurons, num_layers, dtype=int)
      )

      self.encoder = MLP(decoder_dims)

    def forward(self, x):
      print('mlp decoder')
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
    ):
      super().__init__()
      encoder_dims = list(
          np.linspace(num_neurons, latent_dim, num_layers, dtype=int)
      )

      self.encoder = MLP(encoder_dims)
    print('mlp encoder')
    def forward(self, x):
      return self.encoder(x)
    
class VAEEncoder(torch.nn.Module):
  def __init__(
        self,
        latent_dim,
        num_neurons,
        num_layers,
    ):
      super().__init__()
      
      # TODO: separate layer nums for mu and var?
      
      self.mu_net = MLPEncoder(latent_dim, num_neurons, num_layers)
      self.var_net =  MLPEncoder(latent_dim, num_neurons, num_layers)
      
  def forward(self, x):
    print('vae encoder')
    return self.mu_net(x), self.var_net(x)

class PoissonVAE(nn.Module):
    def __init__(
        self,
        encoder_num_layers: int,
        num_neurons: int,
        decoder_num_layers: int,
        latent_dim: int,
    ) -> None:
        super().__init__()
        self.encoder_num_layers = encoder_num_layers 
        self.decoder_num_layers = decoder_num_layers 
        self.num_neurons = num_neurons
        self.latent_dim = latent_dim
        
        # init encoder and decoder
        self.encoder = VAEEncoder(latent_dim, num_neurons, encoder_num_layers)
        self.decoder = MLPDecoder(latent_dim, num_neurons, decoder_num_layers)
        self.soft_plus = torch.nn.Softplus()

    def forward(self, batch):
      # TODO: make this parameterize the entire dist (both mu and sigma network )
      mu, var = self.encoder(batch)
      
      # TODO: reparameterize here - sample latents from 
      # mu and var but without using randomness in mu and var
      z = mu # TODO - reparam
      # we use softplus as rates are always > 0
      rate_preds = self.soft_plus(self.decoder(z))
      
      return rate_preds, mu, var
      
      