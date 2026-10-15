(methods)=

# Models

Latents currently provides group factor analysis (GFA), a Bayesian dimensionality
reduction model for static, multi-group observations. GFA discovers latent variables
that explain variation within individual groups or shared variation across groups.

The GFA guide explains the model assumptions, automatic relevance determination
(ARD), approximate inference, and interpretation of fitted results.

Additional static and time-series models will be documented when their public
implementations are available.

```{toctree}
:maxdepth: 1

Group factor analysis (GFA) <gfa/index>
```

For complete workflows, see the {doc}`GFA example gallery
</auto_examples/gfa/index>`. The {doc}`GFA benchmarks </auto_benchmarks/gfa/index>`
evaluate computational scaling and recovery of known structure across simulated data
regimes.
