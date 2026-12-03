# foograd cheat sheet

Insights picked up while building the engine, one section per idea.
Updated as each phase adds something new.

---

## 1. The one rule behind every backward pass

- `x.grad` always has the **shape of `x`**.
- `out.grad` always has the **shape of `out`**. It is fixed by the forward pass; it never changes depending on which input you are computing.
- A backward pass is: take `out.grad`, combine it with the local derivative, then **get it back to the input's shape**.
- Always accumulate: `x.grad += ...`, never `=`. A node used twice must collect gradient from both uses.

---

## 2. Broadcasting (forward)

Line shapes up **from the right**. Per dimension:

| left | right | result |
|---|---|---|
| equal | equal | that size |
| 1 | n | n (the 1 is copied) |
| missing | n | n (padded on the left as 1, then copied) |
| m | n, m != n, neither 1 | **error** |

```
(3, 2)    + (2,)   -> (3, 2)
(3, 4)    + (3, 1) -> (3, 4)
(2, 3, 4) + (3, 1) -> (2, 3, 4)
(3, 1)    + (1, 4) -> (3, 4)
(3, 2)    + (3,)   -> error   (2 vs 3 on the right)
(3, 2)    + ()     -> (3, 2)
```

---

## 3. Copy forward, sum backward (and the reverse)

| forward | backward |
|---|---|
| **broadcast** (a value is copied to many places) | **sum** the gradients from those places back in |
| **sum** (many values collapse into one) | **broadcast** the gradient back out to all of them |

These are mirror images. Whenever a value is reused, its gradients add up.

### `unbroadcast(grad, shape)`, in this order

1. While `grad.ndim > len(shape)`: `grad = grad.sum(axis=0)` (dims padded on the left never existed in the input).
2. For each axis `i` where `shape[i] == 1` and `grad.shape[i] != 1`: `grad = grad.sum(axis=i, keepdims=True)` (the input had size 1 and was copied).

Example: grad `[[1,0],[2,0],[3,1]]` back to `(2,)` gives `[6, 1]`.

---

## 4. Elementwise ops

| op | local grads | note |
|---|---|---|
| `a + b` | 1, 1 | `unbroadcast(out.grad, a.shape)` |
| `a * b` | `b`, `a` | **multiply first, then unbroadcast**: `unbroadcast(b.data * out.grad, a.shape)` |
| `a ** n` (scalar n) | `n * a**(n-1)` | don't forget `* out.grad` |
| `-a`, `a - b`, `a / b` | built from `+`, `*`, `**` | no new backward code needed |

---

## 5. Matmul (2-D)

`out = A @ B`, with `A (m,k)`, `B (k,n)`, `out (m,n)`.

```
A.grad += out.grad @ B.T     (m,n) @ (n,k) -> (m,k)
B.grad += A.T @ out.grad     (k,m) @ (m,n) -> (k,n)
```

**Don't memorise it, derive it from shapes:** take `out.grad` and the *other* input (transposed if needed), and order them so the shapes produce the input's shape.

- `(a,b) @ (c,d)` needs `b == c` and gives `(a,d)`.
- Transpose swaps rows and columns: `(m,n) -> (n,m)`, `T[i][j] = X[j][i]`. The diagonal stays put.

Intuition with an all-ones `out.grad`:

```
A = [[1,2],[3,4]]   B = [[5,6],[7,8]]
A.grad = [[11,15],[11,15]]   each row = row sums of B    (5+6, 7+8)
B.grad = [[4,4],[6,6]]       each row = column sums of A (1+3, 2+4)
```

Matmul is **not commutative**: `__rmatmul__(self, other)` means `other @ self`.

---

## 6. Reductions: sum and mean

Backward = broadcast `out.grad` back to `x.shape`. The catch is **axis alignment**.

With `x = [[1,2,3],[4,5,6]]` `(2,3)`:

| forward | `s.shape` | upstream `s.grad` | `x.grad` |
|---|---|---|---|
| `x.sum()` | `()` | `1` | all ones |
| `x.sum(axis=0)` | `(3,)` | `[10,20,30]` | `[[10,20,30],[10,20,30]]` (columns constant) |
| `x.sum(axis=1)` | `(2,)` | `[10,20]` | `[[10,10,10],[20,20,20]]` (rows constant) |
| `x.sum(axis=1, keepdims=True)` | `(2,1)` | `[[10],[20]]` | `[[10,10,10],[20,20,20]]` |
| `x.mean()` | `()` | `1` | all `1/6` |

The gradient goes back **along the axis that was summed**.

**The gotcha:** `np.broadcast_to(s.grad, x.shape)` aligns from the right.

- `axis=1`: `(2,)` vs `(2,3)` gives 2 vs 3, an **error**. You need `(2,1)`.
- `axis=0`: `(3,)` vs `(2,3)` happens to work, because the summed axis wasn't the last one. **Testing only `axis=0` hides the bug.**
- Fix: `np.expand_dims(s.grad, axis)` puts the removed size-1 dim back in place.
- Not needed when `keepdims=True` (the dim is still there) or `axis=None` (a `()` scalar broadcasts to any shape).

`mean = sum / N`, where `N = x.size / out.size` (the number of elements averaged into each output). Each element's grad is divided by `N`.

---

### Reshape

Same numbers, same reading order (row by row), different row breaks. The backward is a reshape back: `x.grad += out.grad.reshape(x.shape)`.

- Use `x.shape`, not the `reshape` argument: the argument is the *output* shape (and may be `-1`).
- `.T` can have the right shape and still be wrong: it **changes the reading order**, so gradients land in the wrong slots.
- Test with a **distinct gradient per slot** (weights `10..60`, or `** 2`). With an all-ones gradient a `.T` backward passes.
- Use `x` twice to catch `=` instead of `+=`, e.g. `x.reshape(-1) * x.reshape(-1)`.

---

## 7. Gradcheck

- Central difference: `(f(x + eps) - f(x - eps)) / (2 * eps)`, one element at a time.
- `backward()` seeds `out.grad` with ones, which is the same as the gradient of `out.sum()`. So compare against the numerical grad of `f(x).data.sum()`.
- Compare with `np.allclose(..., atol, rtol)`, never `==`.
- Prove the checker works: a deliberately broken backward must make gradcheck **return False**.
- Use **non-square** shapes: a wrong transpose then fails with a shape error instead of hiding.
- Use a **seeded** RNG (`np.random.default_rng(0)`) and small float inputs (e.g. `uniform(0.5, 2)`) so `/` and `**` stay well behaved and failures are reproducible.
- `np.random.default_rng(0)` **returns** a generator; it does not seed the global `np.random`. Keep it (`rng = ...`) and draw from `rng`.
- **Don't end on the op under test.** `backward()` seeds the last node with ones, so a backward that forgets `* out.grad` still passes. Chain something after it, e.g. `x.sum() ** 2`, so `out.grad != 1`.

---

## 8. Testing lessons

- **Expected values must come from somewhere independent**: hand-worked numbers or numerical gradients. Checking `a.grad == ones @ b.T` just repeats the code under test and passes even when it's wrong.
- Make sure a test fails **for the right reason**. A 2-D `(3,2) @ (3,2)` "unsupported shape" test passed because NumPy raised its own error, not ours.
- Check error messages with `pytest.raises(ValueError, match="...")` (it is a regex search).
- Hand-check one small case before trusting a big one.
- Gradcheck only compares backward with **your own forward**. A `mean(axis=0)` that divides by the wrong `N` still passes it. Hand values on `out.data` catch that.
- A green suite says nothing about arguments no test passes: an inverted `keepdims` condition in `sum` went unnoticed because every test used the defaults. Parametrize over the options.

---

## 9. NumPy / Python gotchas

- `ndarray <op> Tensor`: NumPy's operator runs first and either errors (`@`) or silently loops elementwise, returning an object array of Tensors (`+`). Fix: `__array_ufunc__ = None` on the class makes NumPy return `NotImplemented`, so Python calls our reflected method.
- `np.array(data)` copies; `np.asarray(data)` may alias the caller's array.
- `list.copy()` is shallow: the arrays inside are still shared.
- `ndarray.data` is a memoryview (it even has `.ndim`), so a missed `_coerce` can half-work instead of failing.
- `raise ValueError(...)`, not `return ValueError`.
- A 1-tuple is `(3,)`, not `(,3)`.
- `np.zeros_like(tensor)` on a Tensor (not `tensor.data`) gives a 0-d **object** array `array(0, dtype=object)`. It even passes `assert_array_equal(grad, [0])` by broadcasting. Use `p.data` or `p.grad`, and assert shape and dtype.

---

## 10. Modules and parameters

- `Parameter` is a `Tensor` subclass with no new behaviour. It only marks "a Module should train this".
- Ops build plain `Tensor(...)`, so `param * 2` is a `Tensor`, not a `Parameter`. Only the tensors stored on the module count as parameters.
- `Module.__call__(*args, **kwargs)` just forwards to `forward(*args, **kwargs)`. Don't drop the arguments.
- `parameters()` walks `vars(self)`: a `Parameter` is added, a `Module` is searched recursively, a list or tuple is checked item by item, and everything else (plain Tensors, ints, the rng) is skipped.
- Check `Parameter` before `Tensor`: `isinstance(param, Tensor)` is also `True`.
- **Dedupe shared weights by `id()`**, keeping a list as well as a `seen` set. Otherwise a tied Parameter is updated twice per step. Use `id(p)`, not `p` itself, because an elementwise `__eq__` would break `set`/`in`. Keep the list order stable, since optimizer state is stored per parameter in that order.

### Why `zero_grad()`

Every backward does `grad += ...`. Intermediate tensors are new on each forward pass, but parameters live across iterations, so without zeroing their grads add up:

```python
w = Tensor([2.0])
(w * 3).backward()
(w * 3).backward()
w.grad  # [6.], not [3.]
```

The training loop is: `zero_grad()` -> forward -> `backward()` -> update. Accumulation is on purpose: it lets you sum grads over several small batches before one step.

### Testing lessons from this step

- Don't overwrite the list that holds your Parameters with intermediate results, or you lose the handles you wanted to check.
- Build one loss that touches **every** parameter, e.g. `sum((p**2).sum() for p in params)`, so every expected grad is simply `2 * p.data`.
- Avoid zeros in test data: `Parameter([0])` has grad `2*0 = 0`, so "the grad was computed" proves nothing for it.
- Use shapes other than `(1,)`, otherwise a wrong-shaped grad broadcasts and passes.

---

## 11. Linear layer

`out = x @ W + b` with `x` (N, in), `W` (in, out), `b` (out,) -> `out` (N, out).

- **Rows are samples.** The textbook writes `W @ x` with column vectors and `W` (out, in). We use `x @ W` so a whole batch goes through in one matmul. To convert a hand example, transpose everything.
- No new backward code: matmul + broadcast add already do it.

| gradient | formula | depends on |
|---|---|---|
| `b.grad` | `out.grad.sum(axis=0)` | only `out.grad` (copy forward, sum backward) |
| `W.grad` | `x.T @ out.grad` | the inputs |
| `x.grad` | `out.grad @ W.T` | the weights |

With `out.sum().backward()` the seed is all ones, so `b.grad == [N, N, ...]`.

### He initialization

Each output sums `in` products, so with unit-variance inputs and weights its variance grows like `in` (std like `sqrt(in)`; 784 inputs -> ~28x bigger). Stacked layers blow up or, if too small, fade to 0. Scale weights by `1/sqrt(in)` to keep variance steady; ReLU zeroes about half its inputs, so He uses `std = sqrt(2 / in)`. Bias starts at zeros.

### Random generators

A `Generator` is a stream: each draw advances it. One seeded `rng` shared by two layers gives them **different** weights (that's what you want in a model). For identical weights, create two generators with the same seed.

### Testing lessons from this step

- Assert the thing the test is named after: a bias-grad test that only checks `W.data.shape` passes even if backward is broken.
- Gradcheck a layer through **all** its inputs (`x`, `W`, `b`): inside `f`, swap the gradcheck-made tensors onto the layer.
- Seed the arrays you feed to gradcheck, not just objects whose values you then overwrite.
- Prove a test has teeth: break the code on purpose (e.g. skip `unbroadcast` for the bias) and watch it fail.
- Use a non-zero bias in forward tests, otherwise "bias is added" is never checked.

---

## 12. ReLU and Sequential

- `ReLU` has **no parameters**: `max(0, x)` holds nothing to tune. It still shapes training by blocking `out.grad` where `x <= 0`. (PReLU's learned slope would be a Parameter.)
- Inheriting from `Module` gives a class its **methods**, not its data. Parameters exist only where an `__init__` sets `self.x = Parameter(...)`; `vars(ReLU())` is `{}`.
- It's a Module so `Sequential` can call every item the same way: `x = layer(x)`.
- Parameter count of a Linear: `in * out + out`. `Sequential(Linear(3,4), ReLU(), Linear(4,2))` -> 4 tensors, 26 numbers. `Linear(784, 128)` alone is 100,480.
- Store layers in a **list** (or tuple): `parameters()` walks lists. In a dict they'd be skipped **silently**: forward/backward still run, the optimizer updates nothing.
- Shapes: rows stay samples throughout; `(N, 3) -> (N, 4) -> ReLU (N, 4) -> (N, 2)`.

### Testing lessons from this step

- A `zero_grad` test must first make grads non-zero (run a backward and assert it), else it passes with a no-op.
- Gradcheck through ReLU with inputs/weights that include negatives; all-positive data means ReLU never blocks and its backward goes untested. Keep values away from the kink at 0.
- Check that test data actually exercises the code: a row whose hidden units are all switched off outputs `b2` whatever the weights are, so comparing it proves nothing.
- Compare against the **same** layer objects; building new ones from a shared rng gives different weights.
- Test `__repr__`: string bugs (stray `f`, leading separator) are invisible otherwise.

---

## 13. Softmax cross-entropy

Logits `(N, C)`: one row per sample, one raw score per class. Targets `(N,)`: the correct class index for each row.

**Pipeline:** logits -> softmax (probabilities) -> take the log-prob of the correct class -> negate -> mean over the batch.

```
softmax(z)_i     = exp(z_i) / Σ_j exp(z_j)           # each row sums to 1
log_softmax(z)_i = z_i - log Σ_j exp(z_j)            # "logsumexp"
loss             = mean over rows of  -log_softmax(z)[target]
```

- **One-hot** picks the target column: `onehot[np.arange(N), targets] = 1`, then `(onehot * log_probs).sum(axis=1)` gives one number per row, shape `(N,)` (not `(C,)`).
- Uniform logits give a loss of `log C`. That's the "random guessing" baseline, e.g. `log 10 ≈ 2.30` for MNIST.
- Certain and right gives a loss of about 0. Certain and wrong gives roughly `max logit - target logit`, which is large but finite.

### Why the max-shift (numerical stability)

- Naive: `exp(1000) = inf`, so `inf / inf = nan`, and one NaN poisons the loss and every gradient.
- The fix is to subtract each row's max first. The largest value is then `exp(0) = 1`, so nothing can overflow.
- It's safe because the shift cancels exactly:
  `(z_i - c) - log Σ exp(z_j - c) = (z_i - c) - (log Σ exp(z_j) - c) = z_i - log Σ exp(z_j)`
- The output doesn't depend on `c`, so `d loss / d c = 0`. Using `logits.data.max(...)` as a constant (outside the graph) therefore loses nothing.

### The gradient: predicted minus true

For one row with target `t`: `loss = -z_t + log Σ exp(z_j)`

- `d/dz_i (-z_t)` is -1 at the target and 0 elsewhere, which gives `-onehot`.
- `d/dz_i log Σ exp(z_j)` is `exp(z_i) / Σ exp(z_j)`, which gives `softmax`.
- With the mean over N rows: **`d loss / d logits = (softmax - onehot) / N`**

Example: softmax `[0.66, 0.24, 0.10]`, target 0, gives the row gradient `[-0.34, 0.24, 0.10]`. Gradient descent raises the correct class and lowers each wrong class in proportion to the probability it took.

### Implementation gotchas

- Use Tensor methods (`.exp()`, `.log()`), not `np.exp` / `np.log`, which raise a TypeError on a Tensor.
- Never route the loss through `.data` and back into a new `Tensor(...)`: that cuts the graph and the gradients come out 0.
- Validate target **values**, not just shape: `3` with C=3 raises an IndexError, and `-1` **silently** wraps to the last class.

### Testing lessons from this step

- A "huge logits" test should check the gradients too. A finite loss can still come with NaN gradients.
- Choose huge-logit targets that are **wrong**, so the loss isn't trivially 0. Hand-compute the result: `max - target logit` per row.
- `assert_allclose` defaults to `atol=0`, so `4.6e-88` vs `0` fails. Pass a small `atol` when the expected value is exactly 0.
- Each `pytest.raises` case should hit a **different** check. Two wrong-length cases leave the range check untested, and vice versa.
- Square inputs (N == C) can hide axis mix-ups. Prefer shapes like `(5, 4)`.

---

## 14. Training loop (SGD)

```python
for step in range(steps):
    loss = cross_entropy(model(x), y)   # forward
    model.zero_grad()                   # clear the previous step's grads
    loss.backward()                     # fresh p.grad for every parameter
    for p in model.parameters():
        p.data -= lr * p.grad           # step downhill
```

- `p.grad` points **uphill** on the loss, so subtract it. `lr` (learning rate) is the step size.
- Update through **`p.data -=`**, not `p = p - lr * p.grad`:
  - `p = ...` only rebinds the loop variable. The model's Parameter never changes, so nothing learns.
  - `p - ...` is a Tensor op, so it builds graph. Updates belong *outside* the graph, like `row_max` in cross_entropy.
- Starting loss: `log C` is the "pure guessing" baseline (1.10 for 3 classes). Random init can start **above** it (about 2.0), because random weights make confident guesses, and confident wrong guesses cost more.
- Overfitting a tiny set on purpose is a pipeline sanity check. 99 parameters can easily memorize 8 points. If they can't, something is broken.
- Loss falls fast at first, then slows: near the minimum the gradients shrink, so `lr * grad` shrinks too.

### What breaking it looks like (2-layer MLP, 8 points, 300 steps)

| Bug | What happens |
|---|---|
| no `zero_grad()` | Grads accumulate (`g1 + g2 + ...`): races down to 0.05, then overshoots to 46.7 |
| `+=` (gradient ascent) | Loss grows **exponentially** (about 1e87). A single layer only grows linearly, because CE grads are capped at 1/N; two layers amplify each other ("exploding gradients") |
| `lr` far too big (50) | Explodes to about 1e25, then bounces in a repeating cycle, never settling |
| `lr` too big (5.0) | **Stalls** at 0.944: 12/16 ReLUs dead (negative for every input, gradient 0, can't recover) |
| `lr` too small (0.001) | 2.02 -> 1.65, still sloping down: correct but slow |

- **Flat vs slow:** a perfectly flat loss is broken (dead units). A slowly falling one is only short on steps or `lr`. Check the slope and the accuracy, not just the value.

### Testing lessons from this step

- Assert on the **final** loss: the no-`zero_grad` run reached 0.05 before blowing up.
- Put prints **before** asserts: pytest shows captured output on failure, but only output printed before the failing line.
- `accuracy == 1.0`, not `>= 0.9`: state what you mean (with 8 samples they're the same test anyway).
