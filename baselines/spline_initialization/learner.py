"""First-order Proto-MAML with an episode-specific backbone and prototype head."""
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from torchvision.models import resnet18


def new_encoder(device):
    encoder = resnet18(weights=None, norm_layer=partial(nn.GroupNorm, 32))
    encoder.fc = nn.Identity()
    return encoder.to(device)


def classify(encoder, initial, support, query, config, training=False):
    labels = torch.arange(5, device=support.device)
    ys = labels.repeat_interleave(config["shot"])
    with torch.set_grad_enabled(training):
        features = functional_call(encoder, initial, (support,))
        prototypes = features.reshape(5, config["shot"], -1).mean(1)
        weight = 2 * prototypes
        bias = -prototypes.square().sum(1)

    # Differentiate each support step locally. The outer derivative treats its
    # displacement as fixed, while retaining the prototype initialization path.
    fast = {k: p.detach().requires_grad_() for k, p in initial.items()}
    w, b = weight.detach().requires_grad_(), bias.detach().requires_grad_()
    for _ in range(config["inner_steps"]):
        with torch.enable_grad():
            logits = F.linear(functional_call(encoder, fast, (support,)), w, b)
            grads = torch.autograd.grad(F.cross_entropy(logits, ys), (*fast.values(), w, b))
        lr = config["inner_lr"]
        with torch.no_grad():
            fast = {k: (p - lr * grad).requires_grad_()
                    for (k, p), grad in zip(fast.items(), grads)}
            w = (w - lr * grads[-2]).requires_grad_()
            b = (b - lr * grads[-1]).requires_grad_()

    with torch.set_grad_enabled(training):
        if training:
            fast = {k: initial[k] + (p - initial[k]).detach() for k, p in fast.items()}
            w = weight + (w - weight).detach()
            b = bias + (b - bias).detach()
        logits = F.linear(functional_call(encoder, fast, (query,)), w, b)
        targets = labels.repeat_interleave(config["query"])
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite query loss")
        accuracy = (logits.detach().argmax(1) == targets).float().mean().item() * 100
    return loss, accuracy


class _KnotProjection:
    def __init__(self, knots, dimension):
        knots = np.asarray(knots, dtype=np.float64)
        self.mean = knots.mean(0)
        centered = knots - self.mean
        if not 1 <= dimension <= np.linalg.matrix_rank(centered):
            raise ValueError("Insufficient affine rank for the selected PCA dimension")
        self.axes = np.linalg.svd(centered, full_matrices=False)[2][:dimension].T
        self.points = centered @ self.axes

    def project(self, embeddings):
        return (np.atleast_2d(embeddings) - self.mean) @ self.axes


class Affine(_KnotProjection):
    """Least-squares affine weights in retained-knot PCA coordinates."""
    def __init__(self, knots, dimension):
        super().__init__(knots, dimension)
        design = np.column_stack([np.ones(len(knots)), self.points])
        self.coefficients, _, rank, singular = np.linalg.lstsq(design, np.eye(len(knots)), rcond=None)
        if rank != design.shape[1]:
            raise ValueError("Rank-deficient affine design")
        self.condition = float(singular[0] / singular[-1])

    def weights(self, embeddings):
        points = self.project(embeddings)
        return np.column_stack([np.ones(len(points)), points]) @ self.coefficients


class Spline(_KnotProjection):
    """Thin-plate RBF with an affine tail in retained-knot PCA coordinates."""
    def __init__(self, knots, dimension):
        super().__init__(knots, dimension)
        affine = np.column_stack([np.ones(len(knots)), self.points])
        size = dimension + 1
        system = np.block([[self.kernel(self.points), affine], [affine.T, np.zeros((size, size))]])
        self.coefficients = np.linalg.solve(system, np.vstack([np.eye(len(knots)), np.zeros((size, len(knots)))]))
        self.condition = float(np.linalg.cond(system))
        np.testing.assert_allclose(self.weights(knots), np.eye(len(knots)), atol=1e-7)

    def kernel(self, points):
        r2 = ((points[:, None] - self.points[None, :]) ** 2).sum(-1)
        return 0.5 * r2 * np.log(r2, out=np.zeros_like(r2), where=r2 > 0)

    def weights(self, embeddings):
        points = self.project(embeddings)
        basis = np.column_stack([self.kernel(points), np.ones(len(points)), points])
        return basis @ self.coefficients


@torch.no_grad()
def embedding(root, support):
    return root(support).mean(0).double().cpu().numpy()


@torch.no_grad()
def mix(bank, domains, weights):
    if not np.isfinite(weights).all() or not np.isclose(sum(weights), 1.0):
        raise ValueError("Invalid spline coefficients")
    # Accumulate per tensor to avoid allocating a stack of seven ResNets.
    params = {}
    for k in bank[domains[0]]:
        value = torch.zeros_like(bank[domains[0]][k])
        for domain, weight in zip(domains, weights):
            value.add_(bank[domain][k], alpha=float(weight))
        params[k] = value
    return params
