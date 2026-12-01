from unittest.mock import patch

import numpy as np
import pytest

from foograd import Linear, Module, Parameter, Tensor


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


@pytest.fixture
def linear_obj():
    yield Linear(4, 5, np.random.default_rng(seed=0))


def test_basic_linear(linear_obj):
    assert linear_obj.W.shape == (4, 5)
    assert linear_obj.b.shape == (5,)

    np.testing.assert_array_equal(linear_obj.b.data, np.zeros((5,)))


def test_linear_has_parameters_of_w_b(linear_obj):
    parameters = linear_obj.parameters()

    # W and b
    assert len(parameters) == 2

    assert parameters[0] is linear_obj.W
    assert parameters[1] is linear_obj.b


def test_same_w_on_same_seed_to_rng():
    lin1 = Linear(2, 3, np.random.default_rng(seed=0))
    lin2 = Linear(2, 3, np.random.default_rng(seed=0))

    np.testing.assert_array_equal(lin1.W.data, lin2.W.data)


def test_linear_he_scale():
    rng = np.random.default_rng(seed=0)
    lin = Linear(1000, 50, rng)

    assert lin.W.data.std() == pytest.approx(np.sqrt(2 / 1000), rel=0.05)


def test_linear_forward():
    layer = Linear(3, 2, np.random.default_rng(seed=0))

    # replace w and b to worked out values
    layer.W = Tensor([[2, -1], [3, 2], [4, 5]])
    layer.b = Tensor([5, -1])

    out = layer(Tensor([[1, 2, 3], [5, 5, 6], [7, 2, 1]]))
    np.testing.assert_array_equal(out.data, [[25, 17], [54, 34], [29, 1]])


def test_linear_bias_grad_sums_over_batch():
    layer = Linear(3, 2, np.random.default_rng(seed=0))
    x = Tensor(np.ones((4, 3)))

    layer(x).sum().backward()

    assert layer.W.data.shape == (3, 2)
    # out.grad is all ones; b.grad sums it over the 4 rows
    np.testing.assert_array_equal(layer.W.grad, np.ones((3, 2)) * 4)
    assert layer.b.grad.shape == (2,)
    np.testing.assert_array_equal(layer.b.grad, [4, 4])
