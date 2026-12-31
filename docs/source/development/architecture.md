(architecture)=

# Package architecture

Latents separates probabilistic building blocks, numerical inference, and
researcher-facing workflows. This separation keeps the common path concise while
allowing lower-level tensor operations to be reused in specialized analyses and future
inference methods.

This page describes the responsibilities and data flow that contributors need to
understand. It intentionally avoids listing every source file. The filesystem and the
{doc}`API reference </reference/index>` provide the current module and object inventory.

A probabilistic model supports two complementary directions. Simulation follows the
generative model forward, from parameters and latent variables to observations. Fitting
and inference use observations to estimate parameters and latent variables. Both
directions should rely on the same probabilistic definitions where their mathematics is
shared.

## Architecture at a glance

Group factor analysis (GFA) currently provides the most complete example of the
architecture. Its default solver uses coordinate ascent variational inference (CAVI).
Each iteration updates the approximate posterior and evaluates the evidence lower bound
(ELBO), the objective used to monitor the variational fit.

```{mermaid}
flowchart TD
    inputs["<b>Fit inputs</b><br/>Observations and fixed prior"]
    start["<b>Starting point</b><br/>Initialization, warm start, or resume"]
    variational["<b>Variational state</b><br/>Current posterior parameters"]
    solver["<b>CAVI solver</b><br/>Iterations, convergence, and callbacks"]
    functions["<b>Pure tensor functions</b><br/>Posterior updates and ELBO"]
    state["<b>Solver state</b><br/>Posterior, history, status, and continuation data"]
    model["<b>Fitted GFA model</b><br/>Persistent observation posterior"]
    result["<b>Fit result</b><br/>Training latent posterior and diagnostics"]

    inputs --> start --> variational --> solver
    solver -->|calls| functions
    functions -->|updated posterior and ELBO| solver
    solver --> state
    state -->|shared fitted parameters| model
    state -->|data-specific output| result
```

The diagram also shows a central separation of responsibilities. Pure tensor functions
implement the variational mathematics. The solver manages their iterative execution.
After fitting, the model retains parameters that apply to future datasets, while the fit
result returns quantities and diagnostics specific to the training data.

## Architectural layers

Each layer answers a different implementation question:

| Layer | Responsibility | Representative namespace |
| --- | --- | --- |
| Shared metadata and probability objects | Describe group structure and common distributions without depending on a particular method | `latents.data`, `latents.distributions` |
| Observation and latent-state components | Represent priors, posterior parameters, concrete samples, and conditional observation models | `latents.observation`, `latents.state` |
| Method package | Compose shared components into one statistical method and its workflows | `latents.gfa` |
| Numerical functions | Implement posterior updates, objective calculations, and other tensor mathematics | `latents.gfa.functional` |
| Fitting machinery | Initialize and iterate an inference algorithm, assess convergence, invoke callbacks, and preserve resumable execution state | `latents.gfa.fitting`, `latents.gfa.callbacks` |
| Model | Provide the main fitting and inference interface and retain fitted parameters | `latents.gfa.GFAModel` |
| Scientific workflows | Simulate data, predict held-out groups, analyze fitted structure, and visualize results | `latents.gfa.simulation`, `latents.gfa.prediction`, `latents.gfa.analysis`, `latents.gfa.plotting` |
| Private infrastructure | Share low-level behavior such as logging and SafeTensors writes across public features | `latents._internal` |

These layers describe responsibilities rather than a required filename template. A new
method can organize its files differently when its inference algorithm or scientific
workflow calls for another structure.

The following sections trace these responsibilities from the typed objects used in the
mathematics, through simulation, fitting, and differentiation, to public interfaces and
persistent files.

## Tensor and probabilistic objects

Latents represents mathematically meaningful collections of tensors with small typed
containers. Examples include Gaussian and Gamma posteriors, Gaussian observation
parameters, observation-model priors, and static latent posteriors. These objects make
shapes and probabilistic meaning explicit without requiring every tensor collection to
be a PyTorch module.

Most of these containers are frozen dataclasses. Their fields cannot be reassigned, but
PyTorch tensors remain mutable objects. Code should treat the contained tensors as
read-only unless mutation is explicitly part of an internal algorithm.

**Shared group metadata.** `GroupLayout` describes contiguous groups along a tensor's
final dimension. It stores group dimensions and optional names, computes the
corresponding slices, and can split a feature-last tensor into group views. Observation
priors, posteriors, simulations, analyses, and predictions share this object so that
group interpretation remains consistent across a workflow.

**Probability objects.** Shared posterior types provide common derived quantities and
sampling behavior. Method-independent Gaussian observation components live under
`latents.observation.gaussian`. The Bayesian Gaussian observation model includes
automatic relevance determination (ARD), which uses groupwise loading precisions to
shrink latent variables that explain little shared variation. GFA composes this
observation model with a static latent-state model and method-specific inference.

**PyTorch modules.** A class becomes an `nn.Module` when it needs callable model
behavior, composition with other modules, or persistent tensors that should move with
`.to()`. Merely containing tensors is not sufficient. Returned posteriors and simulation
results remain ordinary typed objects because they describe values rather than
persistent callable components.

## Generative sampling and simulation

Simulation generates observations according to a model's generative process. A
complete GFA simulation draws observation parameters from their prior, draws static
latent variables, and then draws observations from the conditional Gaussian observation
model. The resulting parameter, latent-variable, and observation tensors remain
available together so that a researcher can compare the results of an analysis with the
values that generated the dataset.

**Component sampling.** Lower-level `sample()` methods and reparameterized `rsample()`
methods draw one type of probabilistic quantity. They are useful independently and
provide the operations from which a method-level simulation is assembled. The
method-level workflow determines the order of those draws, applies options such as a
target signal-to-noise ratio, and returns a coherent result. Using the same components
for simulation and inference helps keep their probability models consistent.

**Independent datasets.** PyTorch's `sample_shape` convention adds leading dimensions
of independent draws. GFA simulation uses those dimensions to generate several datasets
with the same configuration in one call. The number of observations within each
dataset remains a separate quantity.

**Random-number control.** Sampling functions accept an explicit random-number source
where their public interface promises reproducibility. A composed simulation advances
one random stream through parameter, latent-variable, and observation draws. Repeating
the same stream in a compatible environment reproduces the draw sequence, while
changing the draw order also changes later values.

**Recipes and realized results.** A simulation recipe stores the configuration, prior,
and configured seed, while a simulation result stores the tensors that were actually
drawn. A recipe with a seed supports regeneration in a compatible environment. A stored
result restores the exact realized dataset without drawing it again.

## Fitting and state ownership

Several GFA objects contain posterior-related tensors, but they serve distinct roles:

| Object | Contents | Lifetime and purpose |
| --- | --- | --- |
| `GFAModel` | Fixed prior and, after fitting, the shared observation-parameter posterior | Persistent model used for inference, prediction, analysis, and saving |
| `GFAVariationalState` | Observation posterior and training-data latent posterior for one complete variational iterate | Mathematical state passed through posterior updates |
| `GFACAVISolverState` | Variational state, ELBO history, fit status, convergence baseline, numerical safeguards, and continuation settings | Execution state after initialization or a completed solver iteration |
| `GFAFitResult` | ELBO history, final status, and training-data latent posterior | User-facing output of a fit with a recorded stopping status |

The distinction is easiest to see after fitting. The observation posterior describes
parameters shared by any dataset analyzed with the fitted model, so it is retained by
`GFAModel`. The latent posterior depends on the particular observations supplied to
`fit()` or `posterior()`, so it is returned rather than stored on the model.

This division also determines which tensors persist, which objects can restart a fit,
and where validation belongs.

**Persistent buffers.** `GFAModel` is an `nn.Module`. It stores prior and fitted
posterior tensors as registered buffers: tensors that move with `model.to(...)` and
participate in module state, but are not exposed to an optimizer as trainable
`nn.Parameter` objects. CAVI estimates these tensors without a gradient-based optimizer.
`nn.Parameter` is reserved for values intentionally exposed to a gradient-based
optimizer. Any conversion between an optimizer-facing parameterization and a fitted
posterior should therefore remain explicit.

**Fresh fits and warm starts.** A fresh fit constructs a valid variational distribution
from the observations and prior. A warm start supplies a compatible
`GFAVariationalState`, but begins a new history and convergence assessment.

**Seamless continuation.** A resumed fit supplies a `GFACAVISolverState` from the latest
completed iteration. The solver preserves the history, convergence baseline,
diagnostics, and numerical policy needed to follow the same subsequent trajectory as an
uninterrupted run in the same reproducibility environment. Work from a partially
completed iteration can be repeated. `GFAModel` retains a newly fitted posterior only
after the solver returns successfully, so a failed or interrupted fit leaves any
previously fitted model unchanged. A checkpoint callback can preserve the latest
completed solver iteration when partial progress needs to be resumed.

**Validation boundaries.** Tensor containers check their local shapes, data types,
devices, and structural compatibility. Models check public workflow compatibility, such
as observations matching the stored prior. Solvers check numerical policy,
initialization, and continuation requirements. Keeping these responsibilities separate
avoids repeating expensive value checks inside every posterior update.

## Numerical functions and differentiation

**Posterior mathematics.**
The public functions in `latents.gfa.functional` expose individual CAVI updates,
complete iterations, and ELBO evaluation through typed posterior objects. These objects
make the probabilistic meaning, tensor shapes, and validation requirements explicit.
The functions take explicit inputs and return new posterior objects rather than
mutating a model.

**How the CAVI solver runs each iteration.**
During fitting, the solver performs the same sequence of updates many times.
Reconstructing and validating the complete posterior hierarchy after every iteration
would repeat masking, tensor allocation, and object construction that intermediate
calculations do not need. The solver therefore carries the variational parameters in a
compact tensor representation between iterations. It reconstructs the public posterior
objects when returning results or when checkpoints and callbacks require the complete
variational state.

The numerical calculation for one iteration can run directly in PyTorch, called eager
execution, or be optimized with `torch.compile`, called compiled execution. Both modes
use the same update equations. Compilation covers the parameter updates and subsequent
ELBO evaluation. Initialization, convergence decisions, history, callbacks,
interruption handling, and continuation remain ordinary Python control flow.

**Differentiable reuse.**
The default solver runs under `torch.no_grad()` because fitting does not differentiate
through the sequence of CAVI iterations. The underlying tensor functions do not disable
gradient tracking. Calling them in a gradient-enabled context therefore preserves the
PyTorch computation graph used to calculate gradients when their operations support
it.

After fitting, `model.forward(observations)` returns posterior latent means and
`model.posterior(observations)` returns the complete latent posterior. The stored fitted
parameters remain fixed buffers, while the returned posterior mean stays differentiable
with respect to the new observations. This behavior allows a fitted
dimensionality-reduction model to participate in a larger differentiable calculation
without making CAVI itself part of that calculation.

**Discrete model changes.**
Discrete structure changes remain outside these differentiable calculations. Structural
loading masks express exact model constraints throughout fitting. Post-fit compaction
can remove latent variables that are insignificant in every group, but it deliberately
changes tensor shapes and is not part of the smooth inference path.

## Tensor shapes, data types, and devices

**Feature-last shapes.**
Public tensor interfaces use feature-last shapes. The final dimension identifies the
kind of quantity represented by each feature:

| Quantity | Shape |
| --- | --- |
| Static observations for fitting or inference | `(n_samples, observation_dim)` |
| Batched simulated observations | `(*sample_shape, n_samples, observation_dim)` |
| Static latent variables | `(n_samples, latent_dim)` |
| Batched simulated latent variables | `(*sample_shape, n_samples, latent_dim)` |

Here, `sample_shape` contains leading dimensions that index independent simulated
datasets. High-level GFA fitting and inference currently operate on one observation
matrix at a time; callers select one simulated dataset before fitting a batched
simulation result.

**Data type and device propagation.**
Numerical functions preserve the data type and device of their inputs rather than
silently casting tensors. Related priors, posteriors, observations, and solver state must
therefore use compatible data types and devices. Scientific constructors may choose a
documented default, such as `torch.float64`, but importing Latents does not change
PyTorch's global default.

**Persistent and transient tensors.**
Registered model buffers move when a caller uses `model.to(dtype=..., device=...)`.
Transient posterior and result objects are not modules and do not acquire `.to()`
methods merely because they contain tensors. Construct or infer those objects from
tensors already on the intended device and in the intended data type.

## Public and private namespaces

**Supported import paths.**
Public namespaces describe how users should import supported functionality. Private
implementation modules begin with an underscore and may change without preserving their
import paths.

For example, `GFAModel` is implemented in `latents.gfa.model._model`, but users import
it from the public method namespace:

```python
from latents.gfa import GFAModel
```

Specialized workflows use their corresponding public namespaces, such as
`latents.gfa.analysis`, `latents.gfa.fitting`, and `latents.gfa.simulation`. The
`latents._internal` package contains infrastructure shared by the library and is not a
public extension interface.

**Dependency direction.**
Shared packages should not depend on a particular method package. For example,
Gaussian observation components can be reused by GFA or another method, while GFA is
free to compose them with its own priors, solver state, and analyses. This dependency
direction keeps shared mathematical components reusable.

## Persistence boundaries

**Artifact responsibilities.**
Latents uses SafeTensors files with versioned metadata and semantic tensor names. Each
artifact stores only the information required for its purpose:

| Artifact | Stored information | Intended use |
| --- | --- | --- |
| GFA model | Fixed prior and optional fitted observation posterior | Deploy or revisit a fitted model without training-specific outputs |
| CAVI checkpoint | Observation prior and complete solver state after a completed iteration | Resume the same fit after interruption or an increased iteration limit |
| Simulation recipe | Simulation configuration, fixed prior, and seed; no sampled values | Regenerate a dataset from the same random stream in a compatible PyTorch environment |
| Simulation result | Configuration, prior, sampled parameters, latent variables, and observations | Preserve the exact realized dataset without regenerating it |

Model files omit training latent posteriors, fit diagnostics, and solver execution state.
Checkpoint files omit the training observations, which the caller supplies again when
resuming. These boundaries prevent a deployment artifact from accumulating data-specific
or optimization-specific state.

**Schema evolution.**
Schema versions evolve independently for models, checkpoints, simulation recipes, and
simulation results. They are also independent of the Latents package version. A schema
version changes when required metadata, tensor names, shapes, or meanings change. Loaders
validate the artifact type and schema before reconstructing typed objects.

**File-boundary transformations.**
Serialization detaches tensors and makes them contiguous only at the file boundary.
This requirement does not constrain tensor layout during numerical computation. Public
load methods default to the central processing unit (CPU) and accept an explicit target
device.
