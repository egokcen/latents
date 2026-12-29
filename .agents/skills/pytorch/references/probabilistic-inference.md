# Probabilistic inference in PyTorch

## Separate model, state, and solver

Keep these roles distinct even when the high-level API presents them together:

- The model specifies the generative structure and callable transformations.
- Variational state contains the current posterior parameters.
- The solver owns initialization, iteration, convergence, callbacks, and
  optimization-specific configuration, including any discrete execution state that
  affects later updates.
- A fit result contains diagnostics and data-specific outputs that are not intrinsic
  persistent model state.

Do not store a training dataset's latent posterior on the model by default. Return
data-specific posterior objects from inference, and persist them only when the user
requests it.

When a high-level fit mutates a model, update persistent fitted buffers only after the
solver and fit-result construction succeed. A failure or interrupt should leave the
previous fitted model intact unless the public contract explicitly says otherwise.

## Treat initialization as part of inference

Construct a finite, mathematically proper initial variational distribution. Do not
rely on placeholders that become valid only after the first coordinate update: a
gradient-based solver, objective evaluation, callback, or checkpoint may consume the
initial state directly.

Choose data-informed scales when they improve conditioning without changing the model
contract. Handle constant or rank-deficient observations with documented, dtype-aware
variance bounds rather than singular initial covariances.

## Distinguish warm starts from seamless resumes

A warm start initializes a new fit from scientifically compatible posterior or model
state. It may recompute local posteriors, sufficient statistics, caches, and
convergence baselines.

A seamless resume continues from the last completed solver iteration and must produce
the same subsequent trajectory as an uninterrupted solver in the same reproducibility
environment. A checkpoint therefore preserves the variational iterate after the most
recently completed iteration, convergence state, any discrete execution state that
affects later updates, and random-number state when later updates are stochastic. Some
cached or deliberately stale quantities may be part of that execution state even when
they are derivable.

Completed solver iterations are safe points for checkpointing. If an interrupt occurs
mid-iteration, discard the partial work and resume from the most recently completed
iteration; repeating that partial computation is acceptable. Do not persist
coordinate-phase machinery or call posterior-only initialization a seamless resume.

Prefer correct restart semantics over removing every redundant computation. Measure
the redundancy before adding cache persistence or a more complicated update protocol.

## Share mathematical kernels

Express a full coordinate ascent variational inference (CAVI) iteration and its
component updates as pure tensor functions. The group factor analysis (GFA)
solver uses the same updates and objective in eager and compiled execution.
Keep gradient control in the solver so the underlying functions remain usable
in differentiable workflows.

Expose typed posterior objects through public functions so their mathematical roles
and shapes remain clear. A repeated solver may extract their numerical parameters into
a compiler-compatible tensor container, retain that representation between iterations,
and reconstruct the typed state when a public result or complete solver state is
required. Avoid unnecessary cloning or detaching during conversion, and preserve the
dtype, device, and automatic-differentiation connectivity promised by the calling path.

Keep convergence checks, callbacks, checkpointing, and logging outside the numerical
step. Keep discrete model-selection decisions outside differentiated regions.

Dimension deletion changes shapes and makes the solution map discontinuous. During
differentiable or compiled fitting, prefer fixed dimensionality. Use masks for exact
structural constraints, not to turn small posterior relevance into a hard constraint.
If useful, compact a converged model into a smaller deployment model afterward.

## Convergence at the working precision

When fits stop at different iterations, compare the stopping reasons and
objective histories. For GFA, check the spacing between representable values
near the final evidence lower bound (ELBO) against the solver's tolerance.
Two successive ELBO values can round to the same number and trigger convergence
while the posterior parameters are still changing.

To distinguish early stopping from differences in the updates, start both fits
from [matched inputs](reproducibility.md#paired-comparisons) and compare them
after the same number of completed iterations. A shared iteration limit alone
still allows one fit to stop earlier. Check outputs relevant to the analysis.
Nearly identical prediction scores can accompany different estimates of
latent dimensionality.

## Assign validation by layer

- Tensor value objects validate local types, shapes, dtypes, devices, and structural
  compatibility.
- Models validate public workflow compatibility, such as observations matching the
  stored prior and posterior.
- Solvers validate numerical policy, initialization, convergence, and continuation
  invariants.

Avoid repeating the same expensive tensor-value checks inside every coordinate update.
Validation that inspects tensor values may synchronize accelerator execution, so keep
it at an appropriate boundary unless an iteration can newly violate the invariant.

## Linear algebra and covariance structure

- Prefer `torch.linalg.solve` or a suitable factorization over an explicit inverse.
- Use Cholesky-based operations for symmetric positive-definite systems when their
  assumptions hold.
- Preserve batched matrix dimensions rather than looping over independent samples or
  observation rows.
- Restore covariance symmetry explicitly when roundoff can break it.
- Choose jitter or variance floors relative to dtype and problem scale. Document the
  assumption each safeguard protects.
- Store a covariance, precision, or factorization according to downstream operations;
  do not materialize all representations without a consumer.

For future Gaussian-process and linear state-space models, keep kernels and state
models separable. A state model should define covariance or transition structure;
method-specific inference should compose that structure rather than duplicate it.

## Posterior and distribution APIs

Use typed tensor value objects for posterior parameters and derived statistics when
they improve semantic clarity. Avoid a deep class hierarchy that merely mirrors every
probabilistic noun.

For gradient-based inference, distinguish optimizer-facing parameters from constrained
posterior values. Encode positivity, positive-definiteness, structural masks, and
parameter tying in the optimizer parameterization, then construct the public posterior
representation from those constrained values. An explicitly expanded posterior tensor
does not by itself preserve the intended tying during optimization.

Use `torch.distributions` when its batching, event semantics, log probabilities, or
reparameterized sampling materially help. Its distribution sampling API may not accept
an explicit `torch.Generator`; confirm the installed API before promising generator-
controlled draws. Prefer public tensor sampling operations or explicit base-noise
inputs when reproducibility or differentiable reconstruction requires them.

Define whether `forward()` returns a point representation or a distribution. For
dimensionality-reduction modules, returning the posterior mean is composable; expose
the full posterior through a dedicated `posterior()` method.
