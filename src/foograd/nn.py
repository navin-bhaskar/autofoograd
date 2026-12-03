import numpy as np
from numpy.typing import ArrayLike

from foograd.tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data: ArrayLike) -> None:
        super().__init__(data)

    def __repr__(self) -> str:
        """Return string rep of this class"""
        res = super().__repr__()
        return res.replace("Tensor", "Parameter")


class Module:
    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError("Not implemented yet")

    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)

    def parameters(self) -> list[Parameter]:
        """Collects all parameters in the instantiated class and returns them"""
        params = self._get_parameters()
        seen = set()
        filtered_params = []
        # de-dupe logic
        for param in params:
            if id(param) not in seen:
                seen.add(id(param))
                filtered_params.append(param)
        return filtered_params

    def _get_parameters(self) -> list[Parameter]:
        """A recursive helper to get the paramters"""
        result: list[Parameter] = []
        for item in vars(self).values():
            if isinstance(item, Parameter):
                result.append(item)
            elif isinstance(item, Module):
                result += item._get_parameters()
            elif isinstance(item, (list, tuple)):
                for i in item:
                    if isinstance(i, Module):
                        result += i._get_parameters()
                    elif isinstance(i, Parameter):
                        result.append(i)
        return result

    def zero_grad(self) -> None:
        """Set gradient to zero on all the parameters"""
        for p in self.parameters():
            p.grad = np.zeros_like(p.grad)


class Linear(Module):
    def __init__(
        self, in_features: int, out_features: int, rng: np.random.Generator | None = None
    ) -> None:
        super().__init__()
        if rng is None:
            rng = np.random.default_rng()

        self.in_features = in_features
        self.out_features = out_features
        self.W = Parameter(rng.normal(size=(in_features, out_features)) * np.sqrt(2 / in_features))
        self.b = Parameter(np.zeros(out_features))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.W + self.b

    def __repr__(self) -> str:
        return f"Linear(in_features={self.in_features}, out_features={self.out_features})"


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        temp = x
        for layer in self.layers:
            temp = layer(temp)
        return temp

    def __getitem__(self, key) -> Module:
        return self.layers[key]

    def __len__(self) -> int:
        return len(self.layers)

    def __repr__(self) -> str:
        out = []
        for layer in self.layers:
            out.append(repr(layer))

        return f"Sequential({'->'.join(out)})"


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean softmax cross-entropy. logits (N,C), targets int (N,)"""
    if logits.data.ndim != 2:
        raise ValueError(f"logits should have shape (N,C), got {logits.shape}")
    n, c = logits.shape
    if targets.shape != (n,):
        raise ValueError(f"target should have shape ({n},)")
    if targets.min() < 0 or targets.max() >= c:
        raise ValueError(f"targets must be in [0, {c}), got {targets}")
    onehot = np.zeros((n, c))
    onehot[np.arange(n), targets] = 1
    row_max = logits.data.max(axis=1, keepdims=True)
    shifted = logits - row_max
    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
    loss = -(onehot * log_probs).sum(axis=1).mean()
    return loss
