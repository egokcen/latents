(extending-latents)=

# Extending Latents

New methods should fit naturally into Latents without being forced into the exact
structure of group factor analysis (GFA). The existing architecture provides reusable
probabilistic components and conventions, not a template that every method must copy.

This page uses three design exercises to show how those boundaries guide an extension.
The exercises are architectural guidance, not descriptions of implemented features.
Their statistical models, public interfaces, and file organization would require
dedicated design work before implementation.

## Start from the scientific model

An extension begins with the model and the questions that researchers should be able to
answer. Before choosing classes or modules, identify:

- the observed and latent quantities;
- which parameters are point estimates or probability distributions;
- how to generate latent variables and observations from the model;
- the inference algorithm and objective;
- the results that belong on a fitted model; and
- the data-specific outputs that should be returned from inference.

These decisions reveal which existing components have the same mathematical meaning.
Reuse should follow that meaning rather than a superficial similarity in tensor shape.
For example, two methods may share a Gaussian observation model but require different
latent-state models and fitting algorithms.

The {doc}`package architecture <architecture>` describes the current boundaries among
probabilistic objects, numerical functions, solvers, models, and scientific workflows.
An extension can add behavior at one of these boundaries without reorganizing the rest
of the package.

## Design exercise: non-Bayesian factor analysis

Conventional factor analysis models one observation matrix with a lower-dimensional
set of static latent variables. Unlike Bayesian GFA, its fitted observation parameters
are point estimates rather than variational posterior distributions.

**Reusable foundations.** Factor analysis can follow the feature-last observation
convention and reuse applicable Gaussian calculations and static latent-state
components. Its public interface need not expose grouped observations. A one-group
`GroupLayout` would be an internal reuse choice only if it simplified the implementation
without obscuring the method's meaning.

**New behavior.** The method would need typed point-estimate observation parameters.
Its expectation-maximization algorithm would also remain separate from the Bayesian
coordinate ascent variational inference (CAVI) machinery used by GFA. Shared numerical
kernels are appropriate only where the equations and returned quantities have the same
interpretation.

**Public workflow.** A factor-analysis model could retain the same broad lifecycle as
other Latents models: construct a model, fit one observation matrix, infer latent
variables for new observations, and inspect or save the fitted parameters. A companion
simulation workflow could generate latent variables and observations from explicit
model parameters. The eventual design would determine the exact constructor, fit result,
and analysis tools rather than inheriting GFA-specific arguments.

**Validation.** Tests should compare computed log likelihoods and inferred latent means
and covariances with independently derived reference values. They should also verify the
fitting algorithm's expected numerical behavior and assess recovery on controlled data.
Comparisons of loading matrices must account for the sign, ordering, and rotational
nonidentifiability of factor models.

## Design exercise: a time-series method

A method such as delayed latents across multiple groups (mDLAG) adds temporal structure
to latent variables while retaining grouped observations. The observation and
latent-state parts of the model should remain distinct so that temporal structure does
not become embedded throughout otherwise reusable Gaussian code.

**Reusable foundations.** A Bayesian time-series method may reuse `GroupLayout`, the
Bayesian Gaussian observation model, and common posterior distribution objects. Reuse
depends on the model's equations. For example, the observation model may be shared even
when the temporal prior and the mapping from latent variables to observations differ
from GFA.

**New behavior.** The state package would need components that describe temporal
covariance, delays, or other method-specific dynamics. Inference code should use these
state-model components to construct the temporal quantities it needs. Keeping those
definitions separate makes them independently testable and potentially reusable.
Kernel functions and latent-state models should remain separable when more than one
method could use them.

**Data representation.** Time-series tensors place time immediately before the feature
dimension. A complete design must also decide how the public interface represents
independent trials and, if supported, trials with different lengths. Padded tensors and
masks, sequences of tensors, or another representation carry different implications for
batching, compilation, and validation. Latents should choose that representation based
on the intended scientific workflows, API clarity, and computational behavior.

**Simulation.** A forward simulation should draw temporal latent variables from the
same state-model components used to define inference, then generate observations through
the observation model. This shared construction makes simulated data useful for
checking time, delay, and group conventions as well as for demonstrating the method.

**Validation.** In addition to ordinary software and numerical tests, validation should
cover temporal covariance construction, delay conventions, trial boundaries, and
recovery of identifiable temporal structure. Controlled simulations and benchmarks can
then examine recovery across factors such as sequence length, trial count, group count,
observed dimensionality, latent dimensionality, and signal-to-noise ratio.

## Design exercise: a gradient-based GFA solver

A gradient-based solver changes how GFA is fit without changing its generative model.
It should therefore reuse the same priors, public posterior objects, evidence lower
bound (ELBO), and high-level model workflow wherever their meanings remain unchanged.
The existing simulation workflow also remains unchanged because the generative model is
the same.

**Optimizer-facing parameters.** An optimizer needs unconstrained `nn.Parameter`
objects whose transformations enforce positive precision values, positive-definite
covariances, parameter tying, and structural loading masks. These trainable values are
not themselves the public posterior. The solver should construct the typed, constrained
posterior representation explicitly from them. Fixed prior hyperparameters remain
buffers or ordinary typed values rather than optimizer parameters.

**Solver ownership.** The gradient-based solver would own its optimizer configuration,
stopping criteria, history, and any state needed for continuation. It could participate
in the same high-level `model.fit()` workflow while retaining a solver-specific state
type. Warm-start and seamless-resume behavior should be specified for that solver rather
than assumed to match CAVI.

**Differentiation boundaries.** Automatic differentiation is an implementation
mechanism for the solver. The design should state which returned tensors retain a
gradient graph and which values are detached when stored as fitted model state.

**Validation.** Gradient tests should compare derivatives with finite differences or an
independently derived reference, not merely check that a gradient exists. Solver tests
should cover constrained parameterization, initialization, convergence and stopping
behavior, data type and device propagation, and persistence if continuation is
supported. Scientific comparisons with CAVI should focus on fitted distributions and
recovery rather than requiring identical optimization trajectories.

## Questions for any extension

The following questions help keep a new component consistent with the rest of Latents
without predetermining its implementation:

| Area | Questions to resolve |
| --- | --- |
| Scientific meaning | What probability model or transformation does the component represent? Which quantities are identifiable? |
| Reuse | Which existing objects have the same mathematical meaning? Which similarities are only structural? |
| Generative behavior | How are parameters, latent variables, and observations sampled? Does simulation use the same probabilistic components as inference? |
| Tensor interface | What are the feature, sample, batch, trial, and time dimensions? How are data type and device preserved? |
| State ownership | Which values belong to the model, solver, fit result, or a data-specific posterior? |
| Numerical behavior | What initialization, parameterization, factorization, or numerical safeguard keeps the computation valid? |
| Differentiation | Which paths must preserve gradients? Where are discrete decisions or deliberate graph boundaries? |
| Persistence | Does the extension change an existing artifact or require a new schema with its own compatibility policy? |
| Validation | Which software, numerical, differentiation, statistical, and recovery checks support the intended claims? |
| Documentation | Which concepts belong in the user guide, API reference, examples, benchmarks, and developer guide? |

The {doc}`testing guide <testing>` describes the complementary roles of unit tests,
scientific integration tests, and benchmarks. The {doc}`documentation guide
<documentation>` explains how to document a completed extension for researchers and
contributors.
