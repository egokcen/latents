(testing-and-validation)=
# Testing and scientific validation

A test should make a specific failure visible. For a numerical change, start with
a small case whose answer you can calculate independently. Then check how the
change affects a researcher using the model, for example by fitting simulated
data and inferring latent variables for new observations.

## Run and select tests

Follow the {doc}`development workflow <workflow>` to install the test dependencies.
Run [pytest](https://docs.pytest.org/en/stable/) from the repository root.

```sh
# One module or one test
uv run pytest tests/test_gfa/test_config.py
uv run pytest tests/test_gfa/test_config.py::TestGFAFitConfig::test_defaults

# Fast tests
uv run pytest -m "not fit"

# Convergence and expensive fitting tests
uv run pytest -m fit

# Complete suite with coverage
uv run pytest
```

Use `@pytest.mark.fit` when a test relies on fitting to convergence or performs
a materially expensive fit. The rule also applies when a pytest fixture
(reusable test setup) performs the fit. Mark a whole class only if every test
in it meets the criterion.

Keep inexpensive, bounded fits in the fast suite. For example, a test can run a
few iterations to check callback events or an iteration limit. A test that needs
a converged solution to evaluate recovery belongs in the marked suite.

## Organize tests and fixtures

Mirror `src/latents/` under `tests/` where practical. Name test modules
`test_*.py` and test functions `test_*`. Give each test a one-line docstring
stating the behavior it protects. Group related tests in classes when useful.

- Use `_make_*` helpers for small, deterministic objects.
- Use fixtures for shared or expensive setup. Choose the narrowest practical
  scope. Give tests that mutate shared state an independent copy. For example,
  `tests/test_gfa/conftest.py` fits a model once per module and provides
  `fitted_model_copy` for tests that modify it.
- Use `_compute_*` helpers for independent reference calculations. Calling the
  function under test or copying its implementation can reproduce the same bug
  on both sides of the assertion.

## Check observable behavior

Check the values a caller relies on, including array shapes, data types, and
whether the operation modifies its inputs. Test documented errors and warnings
with `pytest.raises` and `pytest.warns`. Match message text when it distinguishes
failure modes or forms part of the documented behavior.

For plots, inspect relevant Matplotlib objects, such as the data in a plotted
line. For callbacks, check which events arrive and what state they expose.
Use coverage reports to locate untested behavior and prioritize gaps by their
likely impact. A workflow test can cover several related public methods.

## Check numerical results

Use exact comparisons for integers, booleans, masks, and values that are exact
by construction. For computed floating-point results, use
`numpy.testing.assert_allclose`. Choose relative and absolute tolerances from
the operation, data type, and expected scale. Near zero, set an absolute
tolerance that reflects the numerical error you expect. Explain unusually
loose tolerances beside the assertion.

Check relevant mathematical properties, such as finiteness, covariance
symmetry, and positive definiteness. Pair these checks with a reference value.
A covariance can be symmetric and positive definite even when its magnitude
is wrong.

### A hand calculation for a latent posterior update

Consider the variational update in `latents.gfa.inference.infer_latents` for
Group Factor Analysis (GFA). Let $x$ have a standard normal prior and let
$\tilde y$ be a single centered observation. Write $\mu_c$ and $v_c$ for the
posterior mean and variance of the loading, and $\bar\phi$ for the expected
noise precision (inverse variance). The update gives the posterior variance
$v_x$ and mean $\mu_x$ of the latent variable $x$ as

$$
v_x = \frac{1}{1 + \bar\phi (\mu_c^2 + v_c)}, \qquad
\mu_x = v_x \, \bar\phi \, \mu_c \, \tilde y.
$$

For $\tilde y = 3$, $\bar\phi = 1$, $\mu_c = 2$, and $v_c = 1$, the loading's
second moment is $2^2 + 1 = 5$. The expected results are
$v_x = 1/(1 + 5) = 1/6$ and $\mu_x = (1/6) \times 1 \times 2 \times 3 = 1$.
Omitting $v_c$ would give $v_x = 1/5$, so the variance check catches a missing
contribution from loading uncertainty.

## Control randomness and statistical variation

Create a local generator with `numpy.random.default_rng` and pass a generator
or seed through the interface where supported. Record enough information to
reproduce failures. For simulation followed by fitting, control the simulation
and initialization seeds separately.

Use exact sample comparisons when testing reproducibility. When testing a
distribution, compare sample statistics with their expected values. Choose a
sample size and tolerance that account for sampling variation and explain the
choice. Keep tests independent of execution order, global plotting state, the
working directory, and wall-clock timing.

## Validate fitting and recovery

- **Optimization.** Check the objective the method actually records. For GFA,
  this is the evidence lower bound (ELBO). Check monotonicity only when the
  algorithm warrants it and allow for numerical error. Verify that the reported
  stopping reason distinguishes convergence from exhausting the iteration limit.
- **Recovery.** Compare quantities that the data can identify. Changing the
  order or signs of loading columns can leave the observation distribution
  unchanged. Align columns before comparing them when signs and order are the
  only ambiguities. When rotations are also equivalent, compare the loading
  subspace or the implied observation covariance.
- **Researcher workflow.** On a reproducible simulated case, fit the model,
  inspect diagnostics, and infer latent variables for held-out observations.
  Use a known property of the simulated data to judge the result. For GFA, one
  such property is which groups share a latent dimension.

## Test persistence

Use pytest's `tmp_path` fixture for saved models and checkpoints. Check that
saving and reloading a model preserves the required parameters, configuration,
and diagnostics. Compare inference on the same new observations before and
after loading. If the model supports resuming a fit, test that behavior
separately from loading the model for inference.

## Distinguish tests from benchmarks

Use a focused test to detect a regression under a specific set of conditions.
For example, test recovery of a known shared dimension in one simulated dataset.
Use the {doc}`benchmark suite <benchmarks>` to study how often recovery succeeds
as sample size or noise changes, or to measure runtime across workloads.
