from typing import List

import torch
import torch.nn as nn

from base_utils import ModelOutput
from base_architectures import BaseEncoder, BaseDecoder


class Encoder_Conv_VAE_CELEBA(BaseEncoder):
    def __init__(self,latent_dim=224):
        BaseEncoder.__init__(self)
        self.input_dim=(3,224,224)
        self.latent_dim=latent_dim
        self.n_channels=3
        
        layers=nn.ModuleList()
        layers.append(
            nn.Sequential(
                nn.Conv2d(self.n_channels,128,kernel_size=4,stride=2,padding=1),
                #输出尺寸 = (H - 4 + 2×1) / 2 + 1 = H/2
                nn.BatchNorm2d(128),  # 对这 128 个通道做归一化
                nn.ReLU()
            )
        )
        layers.append(
            nn.Sequential(
                nn.Conv2d(128,256,4,2,padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU()
            )
        )
        layers.append(
            nn.Sequential(
                nn.Conv2d(256,512,4,2,padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU()
            )
        )
        layers.append(
            nn.Sequential(
                nn.Conv2d(512,1024,4,2,padding=1),
                nn.BatchNorm2d(1024),
                nn.ReLU()
            )
        )

        self.layers=layers
        self.depth=len(layers)

        self.embedding=nn.Linear(1024*14*14,latent_dim)
        self.log_var=nn.Linear(1024*14*14,latent_dim)

    def forward(self,x:torch.Tensor,output_layer_levels: List[int] = None):
        output=ModelOutput()
        max_depth=self.depth

        if output_layer_levels is not None:
            assert all(
                self.depth >= levels > 0 or levels == -1
                for levels in output_layer_levels
            ), (
                f"Cannot output layer deeper than depth ({self.depth}). "
                f"Got ({output_layer_levels})."
            )

            if -1 in output_layer_levels:
                max_depth = self.depth
            else:
                max_depth = max(output_layer_levels)

        out=x
        for i in range(max_depth):
            out=self.layers[i](out)

            if output_layer_levels is not None:
                if i + 1 in output_layer_levels:
                    output[f"embedding_layer_{i+1}"] = out

            if i + 1 == self.depth:
                output["embedding"] = self.embedding(out.reshape(x.shape[0], -1))
                output["log_covariance"] = self.log_var(out.reshape(x.shape[0], -1))    

        return output            

class Decoder_Conv_AE_CELEBA(BaseDecoder):
    def __init__(self, latent_dim: int):
        BaseDecoder.__init__(self)
        self.input_dim = (3, 224, 224)
        self.latent_dim = latent_dim
        self.n_channels = 3

        layers = nn.ModuleList()

        layers.append(nn.Sequential(nn.Linear(latent_dim, 1024 * 28 * 28)))

        layers.append(
            nn.Sequential(
                nn.ConvTranspose2d(1024, 512, 5, 2, padding=2),
                nn.BatchNorm2d(512),
                nn.ReLU(),
            )
        )

        layers.append(
            nn.Sequential(
                nn.ConvTranspose2d(512, 256, 5, 2, padding=1, output_padding=0),
                nn.BatchNorm2d(256),
                nn.ReLU(),
            )
        )

        layers.append(
            nn.Sequential(
                nn.ConvTranspose2d(256, 128, 5, 2, padding=2, output_padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
            )
        )


        layers.append(
            nn.Sequential(
                nn.ConvTranspose2d(128, self.n_channels, 5, 1, padding=1), nn.Sigmoid()
            )
        )

        self.layers = layers
        self.depth = len(layers)

    def forward(self, z: torch.Tensor, output_layer_levels: List[int] = None):
        output = ModelOutput()

        max_depth = self.depth

        if output_layer_levels is not None:
            assert all(
                self.depth >= levels > 0 or levels == -1
                for levels in output_layer_levels
            ), (
                f"Cannot output layer deeper than depth ({self.depth}). "
                f"Got ({output_layer_levels})."
            )

            if -1 in output_layer_levels:
                max_depth = self.depth
            else:
                max_depth = max(output_layer_levels)

        out = z

        for i in range(max_depth):
            out = self.layers[i](out)

            if i == 0:
                out = out.reshape(z.shape[0], 1024, 28, 28)

            if output_layer_levels is not None:
                if i + 1 in output_layer_levels:
                    output[f"reconstruction_layer_{i+1}"] = out

            if i + 1 == self.depth:
                output["reconstruction"] = out

        return output


