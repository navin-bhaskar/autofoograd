from unittest.mock import patch

import numpy as np
import pytest

from foograd import Module, Parameter, Tensor


class Leaf(Module):
    def __init__(self):
        super().__init__()
        self.param1 = Parameter([1, 2])
        self.param2 = Parameter([2, 3])
        self.tensor = Tensor([4, 5])


class Outer(Module):
    def __init__(self):
        super().__init__()
        self.a_leaf = Leaf()
        self.leaves = [Leaf(), Leaf()]
        self.parameter = Parameter([6])


def test_parameter_instance():
    t = Parameter([1])
    assert isinstance(t, Tensor)
    assert t.data.dtype == np.float64
    np.testing.assert_array_equal(t.grad, np.zeros_like(t.data))


def test_leaf_has_two_parameters():
    leaf = Leaf()
    params_in_leaf = leaf.parameters()
    assert len(params_in_leaf) == 2
    assert isinstance(params_in_leaf[0], Parameter)
    assert isinstance(params_in_leaf[1], Parameter)
    assert params_in_leaf[0] is leaf.param1
    assert params_in_leaf[1] is leaf.param2


def test_outer_has_7_parameters():
    # 7 params -> 2*2 (from Leaf list) + 2 (from single leaf) + 1 (parameter)
    outer = Outer()
    params_in_outer = outer.parameters()

    # construct list of all params by hand
    # leaves params
    leaves_params = []
    for leaf in outer.leaves:
        leaves_params.append(leaf.param1)
        leaves_params.append(leaf.param2)

    all_params = leaves_params + [outer.a_leaf.param1] + [outer.a_leaf.param2]
    all_params += [outer.parameter]
    expected_ids = {id(p) for p in all_params}
    assert len(params_in_outer) == 7
    assert {id(p) for p in params_in_outer} == expected_ids


class FakeModule(Module):
    def __init__(self):
        super().__init__()
        self.params = [Parameter([i]) for i in range(1, 6)]
        self.outer = Outer()


def test_zero_grad_clears_grad_on_all_parameters():
    mod = FakeModule()
    params = mod.parameters()

    loss = sum((p**2).sum() for p in params)
    loss.backward()

    # grad is calculated
    for p in params:
        np.testing.assert_array_equal(p.grad, 2 * p.data)

    mod.zero_grad()

    params = mod.parameters()
    # now the grads should be zero
    for p in params:
        assert p.grad.shape == p.shape
        assert p.grad.dtype == np.float64
        np.testing.assert_array_equal(p.grad, np.zeros_like(p.data))


def test_calling_modules_object_fails():
    with pytest.raises(NotImplementedError):
        Module()(1)


def test_calling_module_sends_args_to_forward():
    with patch("foograd.Module.forward") as frwd:
        Module()(1, this="is a sample")
        assert frwd.call_args[0] == (1,)
        assert frwd.call_args[1]["this"] == "is a sample"


class Tied(Module):
    def __init__(self):
        super().__init__()
        self.leaf = Leaf()
        self.w = self.leaf.param1
        self.again = [self.leaf]


def test_duplicate_params_are_not_returned():
    t = Tied()
    params = t.parameters()
    assert len(params) == 2
    assert params[0] is t.leaf.param1
    assert params[1] is t.leaf.param2
