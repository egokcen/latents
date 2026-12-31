Benchmarks
==========

How long will a model take to fit, and what can it recover from the data you have?
The current benchmarks examine group factor analysis (GFA). We measure how
fitting time scales with problem size and use controlled simulations to study
how accurately GFA recovers known structure and predicts held-out observations.

To relate these results to your own data, consider how closely the simulated
conditions resemble your problem. Even at a fixed sample count, recovery depends
on the number of observed features, the number of latent variables, and the
strength of the signal relative to noise.

The downloadable scripts and notebooks use plotting functions and saved results
from the Latents repository. To reproduce the figures without rerunning the studies,
:doc:`set up a local checkout </development/workflow>` and
:doc:`build the documentation </development/documentation>`. The developer guide
explains how we :doc:`design studies </development/benchmarks/design>`,
:doc:`run benchmarks </development/benchmarks/running>`, and
:doc:`calculate recovery metrics </development/benchmarks/metrics>`.
