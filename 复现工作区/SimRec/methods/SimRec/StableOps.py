"""Optional full-candidate log-space objectives. Source mode calls official formulas."""
import math
import torch as t
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from Params import args
from Utils.Utils import infoNCE, KLDiverge


def autograd_row_logsumexp(anchors, candidates, temperature, chunk):
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    if chunk <= 0:
        return t.logsumexp((anchors @ candidates.T) / temperature, dim=-1)
    total = None
    for start in range(0, candidates.shape[0], chunk):
        part = candidates[start:start + chunk]
        def calculate(left, right):
            return t.logsumexp((left @ right.T) / temperature, dim=-1)
        if t.is_grad_enabled() and (anchors.requires_grad or part.requires_grad):
            values = checkpoint(calculate, anchors, part, use_reentrant=False)
        else:
            values = calculate(anchors, part)
        total = values if total is None else t.logaddexp(total, values)
    return total


class _Partition(t.autograd.Function):
    """Exact first-order derivatives, recomputing one candidate tile at a time."""
    @staticmethod
    def forward(ctx, anchors, candidates, temperature, chunk):
        width = candidates.shape[0] if chunk <= 0 else chunk
        total = None
        for first in range(0, candidates.shape[0], width):
            scores = anchors @ candidates[first:first + width].T
            scores.div_(temperature)
            value = t.logsumexp(scores, dim=-1)
            total = value if total is None else t.logaddexp(total, value)
        ctx.save_for_backward(anchors, candidates, total)
        ctx.temperature, ctx.width = temperature, width
        return total

    @staticmethod
    def backward(ctx, gradient):
        anchors, candidates, normalizer = ctx.saved_tensors
        left_grad = t.zeros_like(anchors) if ctx.needs_input_grad[0] else None
        right_grad = t.empty_like(candidates) if ctx.needs_input_grad[1] else None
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


def row_logsumexp(anchors, candidates, temperature, chunk):
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    if getattr(args, 'partition_backend', 'analytic') == 'autograd':
        return autograd_row_logsumexp(anchors, candidates, temperature, chunk)
    return _Partition.apply(anchors, candidates, temperature, chunk)


def stable_info_nce(teacher, student, nodes, temperature):
    if args.numerics == 'source':
        return infoNCE(teacher, student, nodes, temperature)
    teacher = F.normalize(teacher + 1e-8, p=2)
    student = F.normalize(student + 1e-8, p=2)
    anchors = teacher[nodes]
    positive = (anchors * student[nodes]).sum(-1) / temperature
    denominator = row_logsumexp(anchors, student, temperature, args.candidate_chunk)
    denominator = t.logaddexp(denominator, denominator.new_tensor(math.log(1e-8)))
    return (denominator - positive).mean()


def stable_kl_diverge(teacher_scores, student_scores, temperature):
    if args.numerics in ('source', 'faithful'):
        return KLDiverge(teacher_scores, student_scores, temperature)
    target = (teacher_scores / temperature).sigmoid()
    return F.binary_cross_entropy_with_logits(student_scores / temperature, target)


def log_negative(student, left, right, nodes, temperature):
    if args.numerics == 'source':
        return t.log(student.pointNegPredictwEmbeds(left, right, nodes, temperature) + 1e-5)
    anchors = student.MLP.featureExtract(left[nodes])
    candidates = student.MLP.featureExtract(right)
    values = row_logsumexp(anchors, candidates, temperature, args.candidate_chunk)
    return t.logaddexp(values, values.new_tensor(math.log(1e-5)))
