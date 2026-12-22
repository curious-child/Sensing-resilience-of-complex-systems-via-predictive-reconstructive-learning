"""Low-rank layers used for adaptation of the pretrained joint encoder."""
import math

import torch
import torch.nn.functional as functional


class LoRALinear(torch.nn.Module):
    def __init__(self, base, rank, scale):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = scale
        self.A = torch.nn.Parameter(base.weight.new_empty(self.rank, base.in_features))
        self.B = torch.nn.Parameter(base.weight.new_zeros(base.out_features, self.rank))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.base.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + functional.linear(functional.linear(x, self.A), self.B) * self.scale


def attach(model, rank=8, scale=2.):
    model.requires_grad_(False)
    targets = []
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, torch.nn.Linear):
            continue
        parent, _, key = name.rpartition('.')
        attention = name.startswith('cond_pred_model.') and key in ('query_projection', 'value_projection')
        decoder = name.startswith('edge_decoder.lins.') and layer.out_features > 1
        if attention or decoder:
            setattr(model.get_submodule(parent), key, LoRALinear(layer, rank, scale))
            targets.append(name)
    model.pred_y_loss_weight.requires_grad_(True)
    model.recon_loss_weight.requires_grad_(True)
    return targets
