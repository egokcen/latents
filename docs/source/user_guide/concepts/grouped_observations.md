(grouped-observations)=

# Grouped observations and tensor conventions

Latents uses PyTorch tensors directly. This page explains how samples, observed
features, and groups map to tensor dimensions, and how to keep data compatible with a
model.

## Feature-last observations

An observation is one measured feature vector. For static models such as group factor
analysis (GFA), a complete dataset has shape

```text
(n_samples, observation_dim)
```

The first dimension indexes independent samples. The final dimension indexes observed
features. This **feature-last** convention agrees with common PyTorch operations: a
linear map acts on the final dimension while leading dimensions identify samples or
batches.

The observation dimension and latent dimension have different roles:

- `observation_dim` is the number of measured features supplied to the model.
- `latent_dim` is the number of candidate latent variables used to explain those
  measurements.

A loading matrix therefore has shape `(observation_dim, latent_dim)`. Multiplying
latent variables by its transpose maps from the latent space into the observation
space.

## Contiguous observation groups

Multi-group models divide the observed features into related groups. A group might be
a neural population, measurement modality, experimental view, or another collection
whose shared and group-specific variation is scientifically meaningful.

Latents represents groups as contiguous blocks along the final tensor dimension. For
example, a dataset with 4 features in Group A and 3 in Group B is ordered as

```text
[A0, A1, A2, A3, B0, B1, B2]
```

{class}`~latents.data.GroupLayout` stores this layout as lightweight metadata. It does
not contain or copy the observations.

```python
import torch

from latents.data import GroupLayout

observations = torch.randn(100, 7, dtype=torch.float64)
group_layout = GroupLayout(
    (4, 3),
    names=("Group A", "Group B"),
)

print(group_layout.dim)         # 7 observed features
print(group_layout.n_groups)    # 2 groups
print(group_layout.boundaries)  # (4,)
```

The dimensions in `GroupLayout.dims` must sum to the final dimension of the
observation tensor. Names are optional metadata used by analyses and plots.

Groups are not PyTorch batch dimensions. Every sample contains observations from all
groups, and the groups partition the features within that sample.

## Split observations into groups

{meth}`~latents.data.GroupLayout.split` returns one tensor view for each group while
preserving every leading dimension:

```python
group_a, group_b = group_layout.split(observations)

print(group_a.shape)  # torch.Size([100, 4])
print(group_b.shape)  # torch.Size([100, 3])
```

Because the outputs are views produced by PyTorch tensor operations, they preserve
gradient connections to the original tensor. The same layout can split tensors with
additional leading dimensions: a tensor with shape `(..., 7)` is split into tensors
with shapes `(..., 4)` and `(..., 3)`.

## Multiple datasets

Some sampling and simulation functions can generate several independent datasets in
one call. These datasets appear as leading tensor dimensions. For example, a simulated
tensor with shape `(5, 100, 7)` contains five datasets, each with 100 samples and 7
observed features.

High-level GFA fitting and inference currently operate on one dataset at a time. To
fit the first dataset, pass `batched_observations[0]`, which has shape `(100, 7)`.

## Match dtype and device

Observation tensors and model tensors must have the same floating-point dtype and
device. Constructing a model from the data properties makes that relationship
explicit:

```python
from latents.gfa import GFAModel

model = GFAModel(
    group_layout,
    latent_dim=5,
    dtype=observations.dtype,
    device=observations.device,
)
```

GFA models default to `torch.float64` for numerical robustness. Both `torch.float32`
and `torch.float64` are supported, but mixing them within one fit is not. The same rule
applies to central processing unit (CPU) and accelerator tensors: move the model and
data deliberately rather than relying on implicit conversions.

`GroupLayout` contains only Python metadata, so the same object can describe tensors
on any device.

## Structural and analytical groups

The `group_layout` supplied to a GFA model defines its **structural groups**. Each
structural group has its own loading block and automatic relevance determination
(ARD) parameters. This layout is fixed when the model is constructed.

Prediction can use a different `prediction_group_layout` when the scientific question
requires another partition of the same observation space. Suppose the structural
layout above treats Groups A and B as two populations:

```text
Structural groups:  [A0 A1 A2 A3 | B0 B1 B2]
```

A prediction analysis could divide Group A into two smaller subpopulations while
leaving Group B intact:

```python
prediction_group_layout = GroupLayout(
    (2, 2, 3),
    names=("Group A1", "Group A2", "Group B"),
)
```

```text
Prediction groups:  [A0 A1 | A2 A3 | B0 B1 B2]
```

The prediction layout still spans the same seven features in their fitted order.
Passing it to
{func}`~latents.gfa.prediction.predict_leave_group_out` evaluates prediction at this
finer grouping without changing the fitted model.

High-level prediction functions currently require contiguous analytical groups. They
cannot, for example, treat columns 0 and 2 as one group while excluding column 1,
because those columns do not form a single contiguous block in the fitted observation
order.

## Further reading

- {doc}`Modeling framework <modeling_framework>` explains how
  latent-state and observation models generate these tensors.
- {doc}`GFA model guide <../methods/gfa/index>` describes how group structure enters GFA.
- {ref}`Fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>` demonstrates
  grouped fitting and leave-group-out prediction.
- {doc}`Data-layout reference </reference/data>` documents `GroupLayout` in full.
