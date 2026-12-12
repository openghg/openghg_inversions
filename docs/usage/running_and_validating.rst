Running and validating inversions
=================================

Use the staged workflow to separate preparation, prior prediction, sampling,
diagnosis, and postprocessing into inspectable artifacts. It currently supports
standard, multisector, CO₂-only and same-unit linked CO₂/O₂ model recipes.
The CO₂-only route accepts
a saved coherent prepared-input artifact and supports ordinary and cached
fixed-OU execution; see :doc:`co2_model_family` for its commands and output
boundary. The same-unit linked CO₂/O₂ recipe has its own joint handoffs; see
:ref:`linked-staged-commands`.

Scientific validation is broader than a successful software run. Interpret
convergence diagnostics and predictive checks using the
:ref:`standard tutorial diagnostic workflow <standard-rhime-diagnostics>` and
the machine-readable checks in :doc:`staged_workflow`. Before posterior
sampling, follow the :doc:`prior_predictive_checking` tutorial to inspect what
the configured model implies on the concentration scale. In synthetic
experiments with a known true flux, use :doc:`posterior_calibration_checks` to
test whether the reported country and sector uncertainties are calibrated.
Interpret all of these checks in the context of the assumptions and
limitations described in
:doc:`how an atmospheric inversion works <conceptual_inversion>`. Sensitivity
tests and independent comparisons remain essential scientific work, but the
user guide does not yet provide a dedicated end-to-end procedure for them.

.. toctree::
   :maxdepth: 1

   staged_workflow
   multisector_handoffs
   prior_predictive_checking
   posterior_calibration_checks
