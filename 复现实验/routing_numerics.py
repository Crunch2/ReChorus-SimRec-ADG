"""Sparse routing derivatives without a dense node-by-node value gradient."""
import torch
from torch.autograd.function import once_differentiable


class _EdgeValueSpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, values, features, nodes, chunk):
        ctx.save_for_backward(indices, values, features)
        ctx.nodes, ctx.chunk = nodes, chunk
        graph = torch.sparse_coo_tensor(indices, values, (nodes, nodes))
        return torch.sparse.mm(graph, features)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        indices, values, features = ctx.saved_tensors
        value_gradient = feature_gradient = None
        if ctx.needs_input_grad[1]:
            value_gradient = torch.empty_like(values)
            for start in range(0, values.numel(), ctx.chunk):
                stop = min(values.numel(), start + ctx.chunk)
                heads, tails = indices[:, start:stop]
                value_gradient[start:stop] = (gradient[heads] * features[tails]).sum(1)
        if ctx.needs_input_grad[2]:
            graph = torch.sparse_coo_tensor(indices, values, (ctx.nodes, ctx.nodes))
            feature_gradient = torch.sparse.mm(graph.transpose(0, 1), gradient)
        return None, value_gradient, feature_gradient, None, None


def weighted_spmm(indices, values, features, nodes, chunk=32768):
    # The forward remains the same native sparse operation. Only the gradient
    # of the trainable edge values is evaluated at existing edges, in chunks.
    if torch.is_grad_enabled() and values.requires_grad:
        return _EdgeValueSpMM.apply(indices, values, features, nodes, chunk)
    return torch.sparse.mm(torch.sparse_coo_tensor(indices, values, (nodes, nodes)), features)
