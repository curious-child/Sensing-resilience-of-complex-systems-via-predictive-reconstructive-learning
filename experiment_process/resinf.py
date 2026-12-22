import numpy as np
import torch
from torch_geometric.utils import to_dense_adj

from .cache import RESINF


def build_model(classes, checkpoint=None):
    from models.pred_model.resinf import ResInf
    parameters = dict(RESINF)
    if checkpoint is not None:
        parameters.update(checkpoint.get("model_parameters", {}))
    parameters["num_class"] = classes
    model = ResInf(**parameters)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model


def inputs(graph, device):
    """Original virtual-node preprocessing, with explicit zero-degree handling."""
    adjacency = to_dense_adj(graph.edge_index.cpu(), max_num_nodes=graph.num_nodes)[0].numpy()
    adjacency = np.concatenate((adjacency, np.ones((1, len(adjacency)))), axis=0)
    adjacency = np.concatenate((adjacency, np.zeros((len(adjacency), 1))), axis=1)
    out_degree = adjacency.sum(1).astype(np.float32)
    in_degree = adjacency.sum(0).astype(np.float32)
    left, right = np.zeros_like(out_degree), np.zeros_like(in_degree)
    np.power(out_degree, -.5, out=left, where=out_degree != 0)
    np.power(in_degree, -.5, out=right, where=in_degree != 0)
    adjacency = left[:, None] * adjacency * right[None, :]
    x = graph.x.detach().cpu().squeeze(-1).permute(1, 0, 2)
    x = torch.cat((x, x.mean(1, keepdim=True)), dim=1)
    return x.to(device), torch.as_tensor(adjacency, dtype=torch.float32, device=device)


def output(model, graph, classes, device):
    x, adjacency = inputs(graph, device)
    if classes == 2:
        scores = model(x, adjacency).reshape(1)
        prediction = int(scores.detach().item() > .5)
    else:
        scores, probability = model.mclassifier(x, adjacency)
        scores = scores.reshape(1, classes)
        prediction = int(probability.detach().argmax().item())
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite ResInf output; no substitute predictions are generated")
    return scores, prediction


@torch.no_grad()
def predict(model, data, classes, device):
    model.eval()
    return [output(model, graph, classes, device)[1] for graph in data]
