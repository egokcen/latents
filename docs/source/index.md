# Latents

```{eval-rst}
.. raw:: html

   <div class="hero-section">

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item::
      :columns: 12 12 6 6

      .. rubric:: A Python library for latent variable modeling and dimensionality reduction

      Latents focuses on linear probabilistic methods, with implementations
      that mirror the mathematical structure of each model.

   .. grid-item::
      :columns: 12 12 6 6
      :class: hero-artwork

      .. image:: _static/latents-hero.webp
         :alt: Latents hero artwork
         :class: hero-image

.. raw:: html

   </div>
```

```{eval-rst}
.. grid:: 1 1 3 3
   :gutter: 4
   :class-container: feature-highlights

   .. grid-item::

      **Simulate data**

      Generate synthetic datasets with known latent structure and control
      the parameters that give rise to observations.

   .. grid-item::

      **Fit models**

      Fit probabilistic models to simulated or observed data and monitor
      convergence.

   .. grid-item::

      **Interpret results**

      Examine factor loadings, latent variables, and explained variance to
      understand the structure underlying your data.
```

```{eval-rst}
.. raw:: html

   <div class="nav-section">

.. grid:: 2 2 4 4
   :gutter: 3
   :class-container: nav-cards

   .. grid-item-card::
      :link: getting_started/index
      :link-type: doc
      :class-card: nav-card
      :text-align: center

      :octicon:`rocket;2.5em`

      Getting started

   .. grid-item-card::
      :link: user_guide/index
      :link-type: doc
      :class-card: nav-card
      :text-align: center

      :octicon:`book;2.5em`

      User guide

   .. grid-item-card::
      :link: reference/index
      :link-type: doc
      :class-card: nav-card
      :text-align: center

      :octicon:`code;2.5em`

      API reference

   .. grid-item-card::
      :link: development/index
      :link-type: doc
      :class-card: nav-card
      :text-align: center

      :octicon:`tools;2.5em`

      Developer guide

.. raw:: html

   </div>
```

The `dev/numpy` branch supports continued development of NumPy methods and
serves as a reference for future work. The primary development direction for
Latents is PyTorch. No further NumPy package releases are currently planned.

```{toctree}
:maxdepth: 2
:hidden:
:titlesonly:

getting_started/index
user_guide/index
reference/index
development/index
auto_examples/index
auto_benchmarks/index
```
