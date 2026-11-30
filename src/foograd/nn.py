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
