(benchmark-metrics)=

# Benchmark metrics

The {doc}`Benchmark Gallery </auto_benchmarks/index>` studies how well group
factor analysis (GFA) recovers known structure and predicts new observations.
This page explains how to choose and interpret the metrics behind those
comparisons.

## Measuring recovery

In a simulation, we know the parameters and latent variables that generated
the observations. Which quantities we compare depends on the scientific
question. For example, we can check whether a fit recovered the number of
latent variables and whether those variables explain the same variation
across features.

| Scientific question | How we measure it |
| --- | --- |
| How accurate are the estimated offsets and variances? | {ref}`Relative error <benchmark-relative-error>` against the generating values |
| Did we recover the same patterns of variation? | {ref}`Subspace error and loading energy <benchmark-loading-subspace>` for the generating and fitted loadings |
| How well did we recover the underlying signal? | {ref}`Coefficient of determination <benchmark-scoring>` ($R^2$) against the noise-free training signal |
| How well can we predict one group from the others? | {ref}`Prediction scores <benchmark-scoring>` ($R^2$ and mean squared error) on held-out observations |
| Did we recover the number of latent variables? | {ref}`Signed difference <benchmark-generating-count>` between selected and generating counts |

We can also ask whether {ref}`two fits agree <benchmark-fit-agreement>` on
which groups share latent variables. Agreement alone cannot tell us whether
either fit recovered the generating structure.

### Notation

We follow the {ref}`GFA guide <gfa-method>`. For each of $N$ samples, a vector
$\mathbf{x}_n \in \mathbb{R}^K$ contains the values of the $K$ generating
latent variables. Each of the $M$ observation groups has its own loadings
for those variables. Group $m$ has $D_m$ observed features. Its loading matrix
$\mathbf{C}^{(m)} \in \mathbb{R}^{D_m \times K}$ maps the latent variables into
observation space, and its offset $\mathbf{d}^{(m)} \in \mathbb{R}^{D_m}$ sets
the mean of each feature.

We use a hat to distinguish an estimate from its generating value. Angle
brackets $\langle \cdot \rangle$ denote an expectation under the fitted model's
approximate posterior. For example, the estimate of the generating loading
matrix $\mathbf{C}^{(m)}$ is its posterior mean
$\hat{\mathbf{C}}^{(m)} = \langle \mathbf{C}^{(m)} \rangle$.

## Parameter recovery

The {ref}`recovery and prediction study <sphx_glr_auto_benchmarks_gfa_plot_1_recovery.py>`
fits GFA with the same number of latent variables used to generate the data.
It reports relative errors for offsets, observation noise variances, and the
variances that govern the loadings.

(benchmark-relative-error)=
### Relative error

The same absolute error can be small on the scale of one dataset and large
on the scale of another. Relative error expresses the discrepancy as a fraction
of the magnitude of the generating values.

Let $\boldsymbol{\theta}$ collect all generating values of one parameter type
across groups into a vector, and let
$\hat{\boldsymbol{\theta}}$ collect their estimates in the same order.
Using the Euclidean norm $\lVert\cdot\rVert_2$, the relative error is

$$
\frac{\lVert\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}\rVert_2}
     {\lVert\boldsymbol{\theta}\rVert_2}.
$$

For example, if the generating offsets are $(3, 4)$ and the estimates are
$(3, 5)$, the error vector has length 1 and the generating vector has length
5. The relative error is $1/5 = 0.2$. With generating offsets of $(30, 40)$
and estimates of $(30, 41)$, the same one-unit error gives a relative error
of $1/50 = 0.02$. The metric can exceed one and is undefined if the generating
vector is zero.

Each fit contributes one error per parameter type. The Gallery averages these
errors across independent repetitions of the same experimental condition.

### Offsets and variances

For feature $i$ in group $m$, the benchmark compares the generating offset
$d_i^{(m)}$ with its posterior mean $\hat d_i^{(m)} = \langle d_i^{(m)}\rangle$.
The other two comparisons involve *precisions*, the reciprocals of variances.

- The noise precision $\phi_i^{(m)}$ controls the observation noise of feature
  $i$ in group $m$.
- The automatic relevance determination (ARD) precision $\alpha_j^{(m)}$
  controls how strongly the loadings of latent variable $j$ in group $m$ shrink
  toward zero. Its reciprocal is the variance of each loading in that column
  under the prior, conditional on the precision.

For either type of precision $\tau$, the benchmark compares the generating
variance $v$ with the estimate $\hat v$ obtained by inverting the posterior
mean precision.

$$
v = \frac{1}{\tau},
\qquad
\hat v = \frac{1}{\langle \tau \rangle}.
$$

The order of these operations matters. Averaging the reciprocal precision,
$\langle 1/\tau \rangle$, generally gives a different value. The
{ref}`posterior predictive signal-to-noise ratio <gfa-loading-energy>`, for example,
uses that second calculation for the noise variance.

### Matching latent variables

Feature indices tell us which offsets and noise variances to compare. ARD
variances also depend on the latent index, and fitting can change the order
and signs of the latent variables. Suppose the first fitted variable tracks
the second generating variable with its sign reversed. We match these two
variables and, in every group, compare the ARD variance of fitted variable 1
with that of generating variable 2. The sign reversal leaves the variance
unchanged.

To find these correspondences, we compare the generating latent values with
their fitted posterior means across the same $N$ training samples. Let $r_{jk}$
be the Pearson correlation between generating variable $j$ and fitted variable
$k$. A permutation $\pi$ pairs generating variable $j$ with fitted variable
$\pi(j)$. We choose a permutation $\hat{\pi}$ that maximizes the sum of
absolute correlations over all $K$ pairs.

$$
\hat{\pi} \in \underset{\pi}{\operatorname{argmax}}
\sum_{j=1}^{K} \lvert r_{j,\pi(j)} \rvert.
$$

Taking absolute values allows sign reversals. Choosing the matches jointly
ensures each fitted variable is used once. If a variable is constant, its
correlation is undefined, so the benchmark assigns it a score of zero for
every match. We reorder the fitted ARD variances using $\hat{\pi}$ before
computing their relative error.

A one-to-one match is most informative when individual latent variables can
be distinguished up to sign and order. If a rotation mixes several variables,
the fitted loadings can span the correct subspace even when the individual
matches are weak.

(benchmark-loading-subspace)=
## Loading subspace recovery

Each loading column describes how the observed features vary together as one
latent variable changes. All linear combinations of the columns form the
*loading subspace*. Comparing subspaces lets us ask whether the fit can
represent the same patterns of variation as the generating model, even when
we cannot match individual latent variables.

We stack the groups' loading matrices vertically so that each column describes
all $D = \sum_{m=1}^M D_m$ features. Let $\mathbf{C} \in \mathbb{R}^{D \times K}$
be the generating matrix. We form $\hat{\mathbf{C}}$ from the posterior
means of the fitted loading columns. The recovery and prediction study uses
all $K$ fitted columns. The
{ref}`dimensionality study <sphx_glr_auto_benchmarks_gfa_plot_2_dimensionality.py>`
uses only the $\hat K$ columns selected after fitting. The two matrices
can therefore have different numbers of columns.

### Symmetric subspace error

One way to compare two subspaces is to see how they represent the same
vector of observations. An *orthogonal projection* gives the closest vector
in a subspace. If the subspaces coincide, both projections give the same
answer for every vector.

Let $\mathbf{P}$ and $\hat{\mathbf{P}}$ be the $D \times D$ matrices that
project onto the generating and fitted subspaces, respectively. For the
generating subspace, $\mathbf{P} = \mathbf{C}\mathbf{C}^{+}$, where $+$
denotes the Moore–Penrose pseudoinverse. We compute $\hat{\mathbf{P}}$ in
the same way using $\hat{\mathbf{C}}$.

We measure the difference between the projections with the Frobenius norm
$\lVert\cdot\rVert_F$, the square root of the sum of squared matrix entries.
The rank of each loading matrix gives the dimension of its subspace.
Dividing by the square root of the sum of the ranks gives the symmetric
subspace error

$$
\frac{\lVert \mathbf{P} - \hat{\mathbf{P}} \rVert_F}
     {\sqrt{\operatorname{rank}(\mathbf{C}) +
            \operatorname{rank}(\hat{\mathbf{C}})}}.
$$

The error ranges from zero for identical subspaces to one for orthogonal
subspaces. Swapping the two matrices leaves the error unchanged. Even if
the fitted subspace contains the entire generating subspace, an extra
independent direction in observation space increases the error, however
little variation lies along that direction.

### Loading energy outside each subspace

How much variation lies outside the subspace? With independent latent
variables of unit variance, each squared loading gives that variable's
contribution to the signal variance of one feature. Summing over all entries
of the loading matrix gives the total signal variance, or *loading energy*.

For the fitted subspace comparison, we square the posterior means of the
selected loadings. The {ref}`shared variance used to select columns
<gfa-loading-energy>` also accounts for posterior uncertainty in the loadings.

**What does the fit miss?** We project each generating column onto the
fitted subspace and subtract the projection from the original column.
The energy in these residuals, divided by the total generating energy,
gives the fraction of generating loading energy outside the fitted subspace.

$$
\frac{\lVert \mathbf{C} - \hat{\mathbf{P}}\mathbf{C} \rVert_F^2}
     {\lVert \mathbf{C} \rVert_F^2}.
$$

**Where does the fit extend beyond the generating subspace?** Reversing
the comparison gives the fraction of fitted loading energy outside the
generating subspace.

$$
\frac{\lVert \hat{\mathbf{C}} - \mathbf{P}\hat{\mathbf{C}} \rVert_F^2}
     {\lVert \hat{\mathbf{C}} \rVert_F^2}.
$$

Misalignment can make both fractions positive even when the subspaces have
the same dimension. When a fit selects no columns, the symmetric error
and the fraction of generating energy missed
are both one. The fitted energy is zero, so the second fraction is undefined.
The study averages that fraction only over fits with positive selected
loading energy.

### An extra dimension with little loading energy

Consider two observed features. Only the first varies with the generating
latent variable. The fit retains two loading columns, both nearly parallel
to the first feature axis.

$$
\mathbf{C} = \begin{pmatrix} 1 \\ 0 \end{pmatrix},
\qquad
\hat{\mathbf{C}} = \begin{pmatrix} 1 & 1 \\ 0.1 & -0.1 \end{pmatrix}.
$$

Adding the fitted columns recovers the first axis. Subtracting them isolates
the second. The fitted columns therefore span the entire plane, giving a
symmetric error of $1/\sqrt{3} \approx 0.58$.

The fit misses none of the generating loading energy. Projecting the fitted
columns onto the first axis removes only their second components, $0.1$ and
$-0.1$. Together they account for $0.02/2.02 \approx 0.99\%$ of the fitted
energy. The fit has gained a dimension, yet nearly all its loading energy
still lies along the generating axis.

## Signal recovery and cross-group prediction

The loadings describe how features vary together. The latent variables
determine how strongly each pattern of variation appears in a given sample.
How accurately can we reconstruct the noise-free signal in the training
samples? In new samples, how well can we predict the observations in one
group from measurements in the others?

**Denoising the training samples.** For each training sample $n$, we know
the signal $\mathbf{s}_n$ that generated the observations before noise was
added. We reconstruct it from all groups using the posterior means of the
loadings, latent variables, and offsets. With $\mathbf{d}$ denoting the
offsets stacked across groups, the two signals are

$$
\mathbf{s}_n = \mathbf{C}\mathbf{x}_n + \mathbf{d},
\qquad
\hat{\mathbf{s}}_n =
\hat{\mathbf{C}}\hat{\mathbf{x}}_n + \hat{\mathbf{d}}.
$$

Reordering the fitted latent variables and their loading columns together
leaves the reconstruction unchanged. The same holds for reversing the sign
of a variable and its column. We can therefore compare the signals without
matching latent variables.

**Predicting a group in new samples.** We draw independent test samples from
the same generating model. For each test sample, we withhold one group and infer
the latent variables from the remaining groups. We use the fitted loadings
and offsets of the withheld group to predict its observations, then compare
the predictions with the actual noisy measurements. Each group takes a turn
as the target. This {ref}`leave-group-out prediction <gfa-prediction-uncertainty>`
requires at least two groups.

(benchmark-scoring)=
### Scoring the estimates

We calculate one score across all groups. For each sample $n$, the target
$\mathbf{t}_n$ and estimate $\hat{\mathbf{t}}_n$ are both vectors of length
$D$, with one entry per feature in the original feature order.

- For denoising, we use the full signal $\mathbf{s}_n$ and its reconstruction
  $\hat{\mathbf{s}}_n$.
- For prediction, the target contains all observed values in the test sample.
  We build the estimate one group at a time. For example, with groups A and B,
  we stack the prediction of A from B above the prediction of B from A.

Let $N$ be the number of samples scored and $\bar{\mathbf{t}}$ the vector
of feature means over those samples. The coefficient of determination is

$$
R^2 = 1 -
\frac{\sum_{n=1}^N \lVert \mathbf{t}_n - \hat{\mathbf{t}}_n \rVert_2^2}
     {\sum_{n=1}^N \lVert \mathbf{t}_n - \bar{\mathbf{t}} \rVert_2^2}.
$$

We pool squared errors and target variation across all groups before taking
the ratio. A group with more total variation therefore contributes more to
the score. The prediction results also include the *mean squared error*,
the numerator of the fraction divided by $ND$.

The recovery and prediction study plots $1-R^2$ so that smaller values
mean better recovery.
Zero indicates a perfect reconstruction or prediction. A value of one
means the estimate has the same squared error as predicting each feature's
mean. Larger values indicate worse performance than that baseline. If no
feature varies across samples, the denominator is zero and $R^2$ is undefined.

### Limits imposed by observation noise

More training samples help us estimate the model parameters. Even if we
knew them exactly, we would still have to infer each sample's latent
variables from noisy measurements. How small could $1-R^2$ be under those
ideal conditions?

For each target feature, the conditional mean minimizes the expected
squared error given the available observations. The minimum error is the
*conditional variance* of that feature. We can sum these variances across
features by taking the *trace* of the conditional covariance matrix,
written $\operatorname{tr}(\cdot)$. The trace adds the diagonal entries,
one variance per feature. Dividing by the total target variance gives the
population limit for $1-R^2$.

**Which groups inform the latent estimate?** Let $S$ be the set of groups
we observe for a sample. Write $\boldsymbol{\Phi}^{(m)}$ for the diagonal
matrix of noise precisions in group $m$. Let $\boldsymbol{\Sigma}_S$ be
the conditional covariance of the latent variables given the observations
in $S$. Its inverse, the conditional precision, is

$$
\boldsymbol{\Sigma}_S^{-1} =
\mathbf{I}_K + \sum_{m \in S}
(\mathbf{C}^{(m)})^\top \boldsymbol{\Phi}^{(m)} \mathbf{C}^{(m)}.
$$

The identity matrix $\mathbf{I}_K$ is the precision of the standard Gaussian
latent prior. Each observed group contributes a term to the sum. Withholding
a group removes its contribution.

**Denoising.** We infer the latent variables from all groups. Their
prior covariance is $\mathbf{I}_K$ and their covariance given all the
observations is $\boldsymbol{\Sigma}_{\mathrm{all}}$. The loadings map both
covariances into observation space, where each feature's signal variance
depends on its own loadings. The fraction of signal variance that remains
unexplained is

$$
1-R^2_{\mathrm{signal}} =
\frac{\operatorname{tr}(\mathbf{C}\boldsymbol{\Sigma}_{\mathrm{all}}\mathbf{C}^\top)}
     {\operatorname{tr}(\mathbf{C}\mathbf{C}^\top)}.
$$

**Leave-group-out prediction.** To predict group $m$, we omit its term
from the precision sum. Write $\boldsymbol{\Sigma}_{-m}$ for the resulting
latent covariance. The target now includes independent observation noise
with covariance $\boldsymbol{\Psi}^{(m)} = (\boldsymbol{\Phi}^{(m)})^{-1}$.
The prediction error covariance $\mathbf{V}^{(m)}$ has two contributions,
one from uncertainty about the latent variables and one from the noise
in the withheld group.

$$
\mathbf{V}^{(m)} =
\mathbf{C}^{(m)}\boldsymbol{\Sigma}_{-m}(\mathbf{C}^{(m)})^\top
+ \boldsymbol{\Psi}^{(m)}.
$$

We add the error variances from each group's turn as the target. The
denominator now includes the noise variance as well. With
$\boldsymbol{\Psi}$ denoting the diagonal noise covariance across all
groups, the fraction of observation variance that remains unexplained is

$$
1-R^2_{\mathrm{pred}} =
\frac{\sum_{m=1}^{M}\operatorname{tr}(\mathbf{V}^{(m)})}
     {\operatorname{tr}(\mathbf{C}\mathbf{C}^\top + \boldsymbol{\Psi})}.
$$

**Interpreting the limits.** Even with the generating parameters held
fixed, some samples are easier to predict than others. The error measured
on a finite dataset can therefore fall above or below the population
limit for that model. The dashed lines in the
{ref}`training sample sweep <sphx_glr_auto_benchmarks_gfa_plot_1_recovery.py>`
show the average of the population limits across generating models.

## Dimensionality recovery and agreement

The dimensionality study asks how often we recover the number of latent
variables that generated the data. The fitting precision study asks whether
changing numerical precision changes our conclusions about how many latent
variables the groups share. Both studies start by deciding which fitted
variables contribute appreciably to each group.

The studies use the {ref}`posterior predictive estimates of shared variance
and noise variance <gfa-loading-energy>`. A variable is selected in a group
if it accounts for at least 2% of that group's shared variance and the
group's estimated signal-to-noise ratio is at least 0.001. The second
threshold matters when the total shared variance is tiny. Even a negligible
contribution can then represent a large fraction of the total.

(benchmark-generating-count)=
### Recovering the generating count

In the {ref}`single-group dimensionality study <sphx_glr_auto_benchmarks_gfa_plot_2_dimensionality.py>`,
we generate data with $K = 10$ latent variables and fit 20 candidates.
We check that every generating variable meets the shared-variance threshold.
After fitting, we count the selected variables, $\hat K$. The signed
dimensionality error $\hat K - K$ is negative for an underestimate, zero
for an exact count, and positive for an overestimate.

The Gallery plots the mean selected count across repetitions. A mean of
10 could come from two fits that selected 9 and 11 variables. Neither fit
recovered the generating count. For each sample count and signal-to-noise
ratio, the benchmark also records how many fits underestimated, matched,
or overestimated the generating count.

(benchmark-fit-agreement)=
### Comparing fits across precisions

In the {ref}`fitting precision study <sphx_glr_auto_benchmarks_gfa_plot_4_execution.py>`,
we fit the same data in single and double precision on the same device.
Both fits start from the same initialization, expressed in the chosen
precision. We evaluate both fits in double precision to keep the scoring
procedure consistent.

For each fitted variable, we identify the exact set of groups in which it
was selected. We count the variable once for that combination and omit
variables selected in no group. Two fits agree on dimensionality when the
counts match for every nonempty combination of groups.

For example, suppose one fit selects a variable shared by A and B and
another specific to C. A second fit selects a variable shared by A and C
and another specific to B. Both fits select two variables in total and
one in each group. They disagree about which groups share a variable.

For each device and training sample count, the Gallery reports how many
fit pairs agree out of all pairs for which both evaluations succeeded.
It also reports the largest absolute difference in pooled held-out $R^2$
across those pairs. The two measures help distinguish a change in the
interpretation of shared structure from a change in predictive accuracy.
