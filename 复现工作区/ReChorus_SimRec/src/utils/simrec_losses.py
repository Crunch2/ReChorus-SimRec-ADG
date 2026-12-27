"""Full-candidate SimRec losses, ported from the verified StableOps.py."""

import math
import torch
import torch.nn.functional as F


class Partition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchors, candidates, temperature, chunk):
        width = candidates.shape[0] if chunk <= 0 else chunk
        total = None
        for first in range(0, candidates.shape[0], width):
            scores = (anchors @ candidates[first:first + width].T) / temperature
            value = torch.logsumexp(scores, dim=-1)
            total = value if total is None else torch.logaddexp(total, value)
        ctx.save_for_backward(anchors, candidates, total)
        ctx.temperature, ctx.width = temperature, width
        return total

    @staticmethod
    def backward(ctx, gradient):
        anchors, candidates, normalizer = ctx.saved_tensors
        left_grad = torch.zeros_like(anchors) if ctx.needs_input_grad[0] else None
        right_grad = torch.empty_like(candidates) if ctx.needs_input_grad[1] else None
        scale = gradient[:, None] / ctx.temperature
        for first in range(0, candidates.shape[0], ctx.width):
            part = candidates[first:first + ctx.width]
            weights = anchors @ part.T
            weights.div_(ctx.temperature).sub_(normalizer[:, None]).exp_().mul_(scale)
            if left_grad is not None:
                left_grad.addmm_(weights, part)
            if right_grad is not None:
                right_grad[first:first + ctx.width] = weights.T @ anchors
        return left_grad, right_grad, None, None


def row_logsumexp(anchors, candidates, temperature, chunk=8192):
    if temperature <= 0:
        raise ValueError('Temperature must be positive.')
    return Partition.apply(anchors, candidates, temperature, chunk)


def info_nce(teacher, student, nodes, temperature, chunk):
    teacher = F.normalize(teacher + 1e-8, p=2, dim=-1)
    student = F.normalize(student + 1e-8, p=2, dim=-1)
    anchors = teacher[nodes]
    positive = (anchors * student[nodes]).sum(-1) / temperature
    denominator = row_logsumexp(anchors, student[1:], temperature, chunk)
    denominator = torch.logaddexp(denominator, denominator.new_tensor(math.log(1e-8)))
    return (denominator - positive).mean()


def soft_label_cross_entropy(teacher_scores, student_scores, temperature):
    target = (teacher_scores / temperature).sigmoid()
    probability = (student_scores / temperature).sigmoid()
    return -(target * (probability + 1e-8).log()
             + (1 - target) * (1 - probability + 1e-8).log()).mean()


def log_negative(anchors, candidates, temperature, chunk):
    values = row_logsumexp(anchors, candidates, temperature, chunk)
    return torch.logaddexp(values, values.new_tensor(math.log(1e-5)))


def adaptive_weights(first, second, main, epsilon):
    combined = first + second
    first, second, combined, main = [F.normalize(value, dim=-1)
                                    for value in (first, second, combined, main)]
    distillation_similarity = (first * second).sum(-1)
    main_similarity = (combined * main).sum(-1)
    return torch.where(main_similarity <= distillation_similarity, 1 + epsilon, 1 - epsilon)
