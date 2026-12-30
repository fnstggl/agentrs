"""Learn paired utility of a probe alone and alongside a companion."""
import torch
from torch import nn


class QuestionValue(nn.Module):
    def __init__(self,features,blind=0,width=64):
        super().__init__()
        self.blind=blind
        self.net=nn.Sequential(nn.Linear(features,width),nn.SiLU(),
                               nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))

    def forward(self,items):
        if self.blind:
            # No conditional forecasts or bank metadata.
            items=items.clone()
            items[...,self.blind:]=0.
        return self.net(items)/5

    def loss(self,items,returns):
        e=self(items)-returns
        # Uniform average of the squared error in every ordered pairwise
        # advantage, plus an equally weighted squared error on levels.
        return 25*(e.square().mean()+2*(e-e.mean(-2,keepdim=True)).square().mean())
