Checking posterior uncertainty against a known truth
====================================================

An inversion reports a posterior mean and an uncertainty for quantities such as
country totals, sector totals and groups of countries. These derived quantities
are called *functionals* here: each is a fixed (linear) function of the flux,
such as the sum of the flux over a country's grid cells and over sectors. This
page explains how to check whether their reported uncertainty is *calibrated*:
whether a 68 % interval contains the true value about 68 % of the time, and a
95 % interval about 95 % of the time.

The check needs the true flux, so it applies to synthetic experiments such as
observing system simulation experiments (OSSEs) and verification games, where
observations are simulated from a known flux. It cannot be applied to a
real-data inversion, where the truth is unknown.
:func:`~openghg_inversions.postprocessing.functional_coverage.functional_coverage`
calculates the scores described below for one inversion run.

How this relates to the other checks
------------------------------------

Each existing check answers a different question, and none of the others
says whether the reported flux uncertainty is right:

.. list-table::
   :header-rows: 1
   :widths: 22 42 12 24

   * - Check
     - Question it answers
     - Needs the truth?
     - Where
   * - Sampler convergence (R-hat, effective sample size, divergences)
     - Are the draws a reliable sample from this run's posterior?
     - No
     - :ref:`rhime diagnose <staged-convergence-check>`,
       :ref:`standard tutorial diagnostics <standard-rhime-diagnostics>`
   * - Prior predictive check
     - Do the priors and observation model imply plausible concentrations?
     - No
     - :doc:`prior_predictive_checking`
   * - Posterior predictive check and Bayesian R²
     - Does the fitted model reproduce the observed concentrations?
     - No
     - :doc:`prior_predictive_checking`,
       :func:`~openghg_inversions.postprocessing.metrics.bayes_r2_by_site`
   * - Functional calibration (this page)
     - Do the reported country and sector uncertainties contain the true
       flux as often as they claim?
     - Yes
     - :func:`~openghg_inversions.postprocessing.functional_coverage.functional_coverage`

Run functional calibration only after the convergence checks pass: unconverged
chains distort posterior SDs and quantiles, so their calibration scores are
meaningless. A good posterior predictive fit does not imply calibrated flux
uncertainty. The model can fit the observations well while flux errors are
moved into boundary conditions or into parts of the domain the observations
cannot see, or while the flux basis is too coarse to represent the truth.

When to use it
--------------

Use functional calibration in synthetic experiments to:

* find out whether a configuration's stated uncertainties can be trusted, or
  whether they are too narrow (overconfident) or too wide;
* compare configurations, such as flux bases, prior widths, aggregation-error
  treatments or observation-error models, on whether their uncertainty is
  honest, not only on how close the posterior mean is to the truth;
* find which kinds of functional are poorly calibrated, such as small
  countries, sector splits, or totals over a group of countries.

Calibration is not accuracy. An inversion with a very wide posterior can be
perfectly calibrated and useless. Report calibration alongside the error of
the posterior mean and the reduction of uncertainty from prior to posterior.

What the function needs
-----------------------

* **Joint posterior draws** of the functionals, such as country totals
  calculated from each posterior sample in the trace (dimensions such as
  ``chain``, ``draw``, ``country`` and optionally ``sector``). Summaries such
  as a mean and SD per country are not enough. A group total such as the EU,
  or a sum over sectors, is formed by summing the draws of its members and
  then taking statistics. Adding member SDs in quadrature would ignore their
  posterior correlation, which is often strongly negative between neighbouring
  countries that the observations cannot separate.
* **The truth** in the same units and over the same period, with the same
  labels. It may already be summed over the dimensions listed in
  ``sum_dims``.
* **The uncertainty scope** of the draws, as ``attrs["uncertainty_scope"]`` or
  an ``uncertainty_scope`` coordinate; see :ref:`uncertainty-scope-caveat`.
  The function raises when no scope is declared, unless ``require_scope=False``.
  xarray arithmetic drops attributes, so attach the scope after the draws have
  been formed.
* Optionally, **prior draws** of the same functionals, for the relative SD
  floor described below.

The scores
----------

All scores are calculated per functional and then aggregated over
functionals. Write :math:`\hat\mu` and :math:`\hat\sigma` for the posterior
mean and SD of a functional, estimated from its draws, and :math:`t` for its
true value.

z-scores and ``rms_z``
~~~~~~~~~~~~~~~~~~~~~~

The z-score is the error of the posterior mean in units of the posterior SD,

.. math::

   z = \frac{\hat\mu - t}{\hat\sigma}.

If the posterior is calibrated and close to Gaussian, the z-scores of many
functionals behave like draws from a standard normal distribution, so their
root mean square, ``rms_z``, is close to 1.

* ``rms_z`` well above 1: errors are larger than the stated uncertainty. The
  posterior is too narrow, biased, or both.
* ``rms_z`` well below 1: errors are smaller than the stated uncertainty. The
  posterior is too wide.
* The sign of ``z`` gives the direction of a bias: positive means the
  posterior overestimates the truth.

Even for a calibrated posterior, ``rms_z`` varies with the number of
functionals :math:`n`: its standard error is roughly :math:`1/\sqrt{2n}` when
the functionals are independent, which is about 0.1 for 50 functionals.
``rms_z`` depends on every error being Gaussian and is dominated by the
largest z-scores, so one functional with a tiny SD can make it huge; see the
SD floor below. Coverage and PIT do not have these weaknesses.

Coverage of central intervals
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each probability :math:`p` in ``intervals`` (default 0.68 and 0.95), the
central :math:`p` interval of a functional runs from its
:math:`(1-p)/2` to its :math:`(1+p)/2` posterior quantile. ``in_interval``
records whether the truth lies inside it, and ``coverage`` is the fraction of
functionals for which it does. A calibrated posterior has coverage close to
:math:`p`. Coverage uses quantiles of the draws, not the mean and SD, so it
works for skewed posteriors, for example with lognormal priors.

* Coverage below :math:`p`: the intervals are too narrow (overconfident).
* Coverage above :math:`p`: the intervals are too wide.

With :math:`n` functionals, the coverage itself is uncertain: even a perfectly
calibrated posterior gives a coverage that varies like a binomial proportion.
``coverage_lower`` and ``coverage_upper`` give a Wilson score interval for it,
at the probability ``confidence`` (default 0.95). The Wilson interval
(Wilson, 1927) behaves well for small :math:`n` and for proportions near 0 or 1,
unlike the simpler normal approximation (Brown et al., 2001). If the nominal
:math:`p` lies outside the interval, the miscalibration is unlikely to be
chance alone, *provided the functionals are independent*; see
:ref:`calibration-assumptions`.

Probability integral transform (PIT)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The PIT of a functional is the posterior probability below the truth: the
fraction of its draws that are smaller than :math:`t`. Draws equal to the
truth count as half (the *mid-rank* PIT), so that a degenerate or discrete
posterior that matches the truth gives 0.5 instead of 0 or 1. If the posterior
is calibrated, the PIT values of many functionals are uniformly distributed on
[0, 1] (Gneiting et al., 2007). Plot a histogram of ``pit`` and read its shape,
as for the rank histograms used to verify ensemble forecasts (Hamill, 2001):

* flat: calibrated;
* U-shaped, with values piled up near 0 and 1: the truth often lies in the
  tails, so the posterior is too narrow;
* hump-shaped, with values piled up near 0.5: the posterior is too wide;
* skewed towards 0: the truth lies below most draws, so the posterior is
  biased high (towards 1: biased low).

PIT looks at the whole distribution, not just the central intervals, and
separates bias from wrong spread. Its resolution is one over the number of
draws, so with 100 draws it cannot distinguish values closer than 0.01.

The SD floor
~~~~~~~~~~~~

A functional with a tiny posterior SD, such as a very small country or one at
the edge of the domain, can get an enormous z-score for an error that is
negligible in absolute terms. One such functional can dominate ``rms_z``.
Two optional floors flag these functionals as ``sd_below_floor``:

* ``min_sd``: an absolute SD, in the units of the draws, below which an SD is
  too small to score.
* ``min_sd_fraction_of_prior``: flag a functional whose posterior SD is below
  this fraction of its prior SD (``prior_draws`` are then required). A value
  of 0.01 flags functionals whose uncertainty the inversion claims to have
  reduced by more than 99 %, which is rarely credible. Every scored functional
  must then have a finite prior SD, from at least two prior draws without NaN;
  otherwise the function raises instead of silently switching the floor off.

Flags and subsets
~~~~~~~~~~~~~~~~~

Each functional carries flags: ``sd_below_floor``, ``retained_only`` (see
:ref:`uncertainty-scope-caveat`), ``nan_draws`` (a NaN in any of its draws)
and ``excluded`` (any flag, or a non-finite ``z``). The aggregates ``n``,
``coverage``, its Wilson bounds and ``rms_z`` are reported for two subsets:

* ``"all"``: every functional with a finite z-score;
* ``"unflagged"``: those that are also not ``excluded``.

Compare the two. If they differ a lot, a few flagged functionals drive the
``"all"`` scores. ``n_unscored`` counts functionals left out of both because
their z-score is not finite (zero SD, NaN draws or a missing truth).

.. _calibration-assumptions:

Assumptions and limits
----------------------

**Independence.** The Wilson intervals treat every scored functional as an
independent trial. Functionals from one inversion are not independent: they
share the same observations, transport model and prior, so their errors are
correlated. Overlapping groups, such as France within the EU, are strongly
correlated, and the function warns about them. Any dimension of the draws
that is not summed, such as ``time``, is pooled: each country-month is one
more trial, although consecutive months of one inversion are correlated. The
effective number of independent trials is therefore smaller than ``n`` and the
Wilson intervals are too narrow. Treat them as a lower bound on the
uncertainty of the coverage. ``aggregate_by=("time",)`` reports the
aggregates per time instead of pooled; ``aggregate_by=("country",)`` reports
them per country, pooled over time.

**One truth per run.** A single run has one truth and one realisation of the
observation noise. Coverage across functionals therefore measures calibration
on average over the functionals of that run, not the calibration of each
functional. To check a single functional, or to get independent trials, repeat
the synthetic experiment with independent noise (and, ideally, truths drawn
from the prior) and pool the results. This is the idea of simulation-based
calibration (Talts et al., 2018). If the truth is not a draw from the prior,
for example a different inventory, miscalibration can come from the prior as
well as from the inversion method. In an OSSE this is often what you want to
measure, but interpret the result accordingly.

**Number of draws.** Interval bounds and PIT values are estimated from the
draws. The bounds of a 95 % interval depend on the tails, so they need a good
tail effective sample size; a few hundred effectively independent draws is a
reasonable minimum. Check ``ess_tail`` in the convergence diagnostics.

**Gaussian assumption.** ``rms_z`` uses only the mean and SD. For skewed
posteriors, rely on coverage and PIT.

**Same units and period.** Draws and truth must describe the same quantity in
the same units over the same period. A unit or period mismatch shows up as a
large bias.

.. _uncertainty-scope-caveat:

Uncertainty scope
-----------------

Some posterior draws carry only part of the uncertainty. The CO₂ outputs record
this in ``uncertainty_scope``; see the description of the two values in
:doc:`co2_model_family`:

``retained_state_conditional``
   The draws vary only the retained basis states. The variance of the
   unresolved native flux, which the basis cannot represent, is left out, so
   the posterior SD of a country total is too small by construction.
``complete_native``
   The draws also include the unresolved native state, for example from
   :func:`~openghg_inversions.postprocessing.unresolved_functionals.complete_functional_draws`.

``functional_coverage`` flags draws whose scope is in
:data:`~openghg_inversions.postprocessing.functional_coverage.RETAINED_ONLY_SCOPES`
(``retained_state_conditional``) as ``retained_only`` and leaves them out of
``"unflagged"``. Any other declared scope counts as complete. The scope may be
an attribute, a scalar coordinate, or a coordinate along non-sample dimensions
such as ``country`` or ``sector``. A sum or group is flagged if any member is.

Current CO₂ country products made without the country functional products,
and all native-grid flux products, have the ``retained_state_conditional``
scope. For draws of these products **every functional is flagged**, the
``"unflagged"`` subset is empty, and its ``rms_z`` and coverage are NaN. This
is by design: such draws cannot show whether the complete uncertainty is
calibrated. The ``"all"`` subset still scores them, but expect it to look
overconfident, because the unresolved variance is missing. Scoring
``complete_native`` draws is the proper calibration test.

Worked example
--------------

This synthetic example has 60 countries with two sectors each. The posterior
is calibrated by construction: its centre is the truth plus noise with the
same SD as the reported posterior spread.

.. code-block:: python

   import numpy as np
   import xarray as xr

   from openghg_inversions.postprocessing.functional_coverage import functional_coverage

   rng = np.random.default_rng(0)
   countries = [f"C{i:02d}" for i in range(60)]
   sectors = ["fossil", "bio"]
   shape = (len(countries), len(sectors))

   truth = xr.DataArray(
       rng.normal(10.0, 3.0, shape),
       dims=("country", "sector"),
       coords={"country": countries, "sector": sectors},
   )
   posterior_sd = 0.5
   centre = truth + posterior_sd * rng.standard_normal(shape)
   draws = centre + posterior_sd * xr.DataArray(
       rng.standard_normal((4, 250, *shape)), dims=("chain", "draw", "country", "sector")
   )
   draws = draws.assign_attrs(uncertainty_scope="complete_native")

   scores = functional_coverage(draws, truth, sum_dims=("sector",))
   unflagged = scores.sel(subset="unflagged", drop=True)
   print(unflagged[["coverage", "coverage_lower", "coverage_upper"]].round(2).to_dataframe())
   print(unflagged["rms_z"].round(2).item())

.. code-block:: text

             coverage  coverage_lower  coverage_upper
   interval
   0.68          0.60            0.47            0.71
   0.95          0.95            0.86            0.98
   1.13

Both nominal probabilities lie inside their Wilson intervals and ``rms_z`` is
close to 1: no evidence of miscalibration. The 68 % coverage of 0.60 is within
the chance variation expected from 60 functionals.

Now keep the same centres but halve the spread, so that the posterior claims
twice the precision it has:

.. code-block:: python

   narrow = (centre + 0.5 * (draws - centre)).assign_attrs(uncertainty_scope="complete_native")
   narrow_scores = functional_coverage(narrow, truth, sum_dims=("sector",))
   narrow_unflagged = narrow_scores.sel(subset="unflagged", drop=True)
   print(narrow_unflagged[["coverage", "coverage_lower", "coverage_upper"]].round(2).to_dataframe())
   print(narrow_unflagged["rms_z"].round(2).item())

.. code-block:: text

             coverage  coverage_lower  coverage_upper
   interval
   0.68          0.27            0.17            0.39
   0.95          0.63            0.51            0.74
   2.27

Both nominal probabilities lie above their Wilson intervals and ``rms_z`` is
about 2, the factor by which the SD is too small. The PIT histograms, with five
bins, show the expected change from roughly flat to U-shaped:

.. code-block:: python

   np.histogram(scores["pit"], bins=5, range=(0, 1))[0]         # [10 11 12 10 17]
   np.histogram(narrow_scores["pit"], bins=5, range=(0, 1))[0]  # [19  7  5  4 25]

Group totals are scored by passing ``groups``, for example
``groups={"EU": ["C00", "C01", "C02"]}``, and tiny functionals are flagged by
passing ``min_sd`` or ``min_sd_fraction_of_prior`` with ``prior_draws``. If the
same draws were declared ``retained_state_conditional``, every functional
would be flagged ``retained_only`` and ``scores["rms_z"].sel(subset="unflagged")``
would be NaN.

Further reading
---------------

* Gneiting, T., Balabdaoui, F. and Raftery, A. E. (2007), “Probabilistic
  forecasts, calibration and sharpness”, *Journal of the Royal Statistical
  Society: Series B*, 69, 243–268,
  `doi:10.1111/j.1467-9868.2007.00587.x <https://doi.org/10.1111/j.1467-9868.2007.00587.x>`_.
* Hamill, T. M. (2001), “Interpretation of rank histograms for verifying
  ensemble forecasts”, *Monthly Weather Review*, 129, 550–560,
  `doi:10.1175/1520-0493(2001)129\<0550:IORHFV\>2.0.CO;2
  <https://doi.org/10.1175/1520-0493(2001)129%3C0550:IORHFV%3E2.0.CO;2>`_.
* Talts, S. et al. (2018), “Validating Bayesian inference algorithms with
  simulation-based calibration”,
  `arXiv:1804.06788 <https://arxiv.org/abs/1804.06788>`_.
* Wilson, E. B. (1927), “Probable inference, the law of succession, and
  statistical inference”, *Journal of the American Statistical Association*,
  22, 209–212,
  `doi:10.1080/01621459.1927.10502953 <https://doi.org/10.1080/01621459.1927.10502953>`_.
* Brown, L. D., Cai, T. T. and DasGupta, A. (2001), “Interval estimation for
  a binomial proportion”, *Statistical Science*, 16, 101–133,
  `doi:10.1214/ss/1009213286 <https://doi.org/10.1214/ss/1009213286>`_.
