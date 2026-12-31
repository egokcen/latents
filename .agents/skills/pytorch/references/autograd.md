# PyTorch autograd and module state

## Preserve graph connectivity

Keep differentiable paths in PyTorch. NumPy or SciPy conversion creates an
intentional graph boundary and must not occur when upstream gradients are expected.

Avoid `.data`, which bypasses autograd version tracking. Use `torch.no_grad()` for
intentional solver updates whose outputs may later be used in gradient-tracked
computations. Reserve `torch.inference_mode()` for outputs that will remain outside
autograd.

Prefer out-of-place expressions on differentiable paths. In-place operations can be
valid in a non-differentiable solver, but verify that they do not modify saved values
or aliased views.

Recompute derived moments and factorizations when needed. Storing derived tensors can
make them stale after an update or disconnect them from their source tensors.

## Avoid unintended accelerator synchronization

Tensor-value checks, `.item()`, and conversion of scalar tensors to Python values may
synchronize accelerator execution. Use them deliberately at public validation,
solver-control, logging, or reporting boundaries. Keep them out of repeatedly called
numerical kernels unless the algorithm requires a host-side decision.

Shape, dtype, device, and Python-type checks usually do not require tensor-value
inspection. Prefer those structural checks when they establish the needed contract.

## Choose state by role

Do not make a class an `nn.Module` solely because it contains tensors.

- Use `nn.Module` for callable model components and compositions.
- Use `nn.Parameter` for values intentionally exposed to gradient-based optimizers.
- Use persistent buffers for non-optimizer tensor state that must move with `.to()`
  and appear in `state_dict`.
- Use non-persistent buffers for movable caches that should not be serialized.
- Use typed value objects for returned posteriors, fit results, and other transient
  tensor bundles.

An inference algorithm can learn a value without making it an `nn.Parameter`.
For example, `GFAModel` keeps fitted estimates in buffers. To fine-tune an
estimate with a gradient-based optimizer, explicitly construct the optimizer's
parameters from the estimate.

Register nested modules through normal attributes, `ModuleList`, or `ModuleDict`.
Create constants from an existing tensor or pass dtype and device explicitly.

## SafeTensors persistence

The PyTorch SafeTensors writer requires dense, contiguous tensors. Normalize model
buffers with `tensor.detach().contiguous()` at the serialization boundary rather than
constraining their layout throughout numerical code. SafeTensors can load tensors
directly onto a requested device; default public load methods to the central processing
unit (CPU) and expose device placement explicitly.

Use versioned semantic tensor keys and metadata instead of treating private module
attribute names as a stable file format. Keep deployment-model files distinct from
solver checkpoints, which also require local variational and execution state.

## Functional differentiation

Prefer pure tensor functions for mathematical updates that must support multiple
execution modes. A solver may assign their results under `torch.no_grad()`, while a
differentiable path calls the same functions with gradient tracking enabled.

Use `torch.func` transforms only when they simplify the implementation or avoid
materializing unnecessary derivatives. Test the transforms and higher-order behavior
promised by the public contract against the supported PyTorch versions.

If implicit differentiation requires `torch.autograd.Function`, pass all transformed
tensors as direct inputs and validate reverse-mode, higher-order, and function-transform
behavior actually promised by the public API.

## Validation

Follow the [differentiability checks](../../../../docs/source/development/testing.md#verify-differentiability)
for the path under test. For example, a fitted `GFAModel` should propagate
gradients to new observations even though fitting ran under `torch.no_grad()`.

Use `torch.autograd.gradcheck` on small double-precision inputs away from
discrete selection thresholds. For vector outputs, a gradient of the sum
can hide errors that cancel across entries. Check the full output or test
vector-Jacobian products in several directions.

`.detach()` shares storage. Clone when an independent value will be mutated. Avoid
`retain_graph=True` unless repeated backward passes genuinely require it.
