"""Reconstruction loss used for the neuronal perturbation experiments."""

def reconstruction_from_probabilities(*, n_nodes, edge_index, negative_edge_index,
        pair_index, probabilities, degree_loss_weight, epsilon=1e-15):
    """The original raw objective with only negative-edge EPS moved inside 1-p."""
    import torch
    import torch.nn.functional as functional
    from torch_geometric.utils import degree
    probabilities = probabilities.reshape(-1)
    pairs = pair_index.to(probabilities.device)
    edges = edge_index.to(probabilities.device)
    negatives = negative_edge_index.to(probabilities.device)
    if (probabilities.numel() != n_nodes * (n_nodes - 1) // 2
            or pairs.shape != (2, probabilities.numel()) or not bool((pairs[0] < pairs[1]).all())):
        raise ValueError("Expected the original decoder's complete upper triangle")
    upper = torch.zeros(n_nodes, n_nodes, device=probabilities.device)
    upper[pairs[0], pairs[1]] = probabilities
    adjacency = torch.max(upper, upper.t())
    positives = edges[:, edges[0] < edges[1]]
    negatives = negatives[:, negatives[0] < negatives[1]]
    pos_loss = -torch.log(adjacency[positives[0], positives[1]] + epsilon).mean()
    probability = adjacency[negatives[0], negatives[1]]
    neg_loss = (-torch.log(1 - probability + epsilon).mean()
        if probability.numel() else probability.new_zeros(()))
    reconstructed = pos_loss + neg_loss
    if degree_loss_weight > 0:
        predicted_degree = adjacency.sum(dim=1)
        true_degree = degree(edges[0], num_nodes=n_nodes, dtype=predicted_degree.dtype)
        normalized = functional.mse_loss(predicted_degree, true_degree) / edges.shape[1]
        reconstructed = (reconstructed + degree_loss_weight * normalized) / (1 + degree_loss_weight)
    return reconstructed
