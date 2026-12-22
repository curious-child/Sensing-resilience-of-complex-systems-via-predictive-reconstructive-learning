"""Replay the original dynamics and negative edge draws for task losses."""
import random
import numpy as np

def seed_original(seed=1029):
    """Set the legacy random seed before constructing/loading each group model."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sample_trajectory_ids(count=16, observations=5):
    if count < observations or observations < 1:
        raise ValueError("Not enough initial-condition trajectories")
    return random.sample(range(count), observations)

def replay_original_negative_sampling(model, edge_index):
    """Replay the original loss's random draw without running the encoder.

    ``num_nodes`` is deliberately omitted, exactly as in the original model.
    Passing the graph's full size would change draws when trailing nodes are
    isolated. Empty-edge evaluation takes the explicit missing-loss branch and
    therefore makes no negative-sampling call.
    """
    if edge_index.numel() == 0:
        return None
    import importlib
    sampler = importlib.import_module("models.pred_model.AE_recon_model").negative_sampling
    positives = edge_index[:, edge_index[0] < edge_index[1]]
    return sampler(positives,
                   num_neg_samples=round(model.neg_samples_ratio * edge_index.size(1)),
                   force_undirected=True)

def evaluate_original(model, graph, *, capture_encoder=False, allow_empty_edges=False):
    """Run original loss -> original latent API, with read-only optional hooks.

    ``trajectory_embeddings`` is the actual input to the original multi-trajectory
    reducer on the latent call. ``encoder_output`` is the encoder output before
    time pooling. Hooks never replace inputs/outputs. Empty graphs are an explicit
    availability case: their original reconstruction objective is undefined.
    """
    import torch
    captured, handles = {}, []

    def observe_trajectories(_module, inputs):
        captured["trajectory_embeddings"] = inputs[0]

    def observe_encoder(_module, _inputs, output):
        captured["encoder_output"] = output[0] if isinstance(output, tuple) else output

    if capture_encoder:
        handles.append(model.traj_reduc.register_forward_pre_hook(observe_trajectories))
        handles.append(model.cond_pred_model.encoder.register_forward_hook(observe_encoder))
    try:
        with torch.no_grad():
            if allow_empty_edges and graph.edge_index.numel() == 0:
                n, m, w, f = graph.x.shape
                flat_x = graph.x.reshape(n * m, w, f)
                decoder = torch.cat((flat_x[:, -model.label_len:],
                                     flat_x.new_zeros(n * m, model.pred_len, f)), dim=1)
                prediction, _ = model.cond_pred_model(flat_x, decoder)
                prediction_loss = (prediction - graph.y.reshape_as(prediction)).square().mean()
                reconstruction_loss = prediction_loss.new_tensor(float("nan"))
            else:
                prediction_loss, reconstruction_loss = model.eval_pred_error(gdata=graph)
            z_mean, z_variance, node_embedding = model.eval_Zlatent(gdata=graph)
        return dict(prediction_loss=prediction_loss, reconstruction_loss=reconstruction_loss,
                    z_mean=z_mean, z_variance=z_variance, node_embedding=node_embedding,
                    **captured)
    finally:
        for handle in handles:
            handle.remove()
