CO₂ model family
================

The advanced CO₂ model family contains the **CO₂-only** and **linked CO₂/O₂**
recipes. O₂ is a tracer in the linked recipe, not a standalone supported model.
The linked recipe begins from scientific arrays that have already been
prepared. The CO₂-only recipe accepts such arrays or builds its preparation from
configured OpenGHG acquisition (see :ref:`co2-configured-preparation`). Neither
recipe is an alternative species setting for the complete standard runner.

The experimental :doc:`surface preparation pilot <surface_preparation>` adds
explicit source transport and centered stable-BC operands for additive-Gaussian
recipes, ordinary fixed-OU likelihoods, and the matched cached fixed-OU samplers.
:doc:`co2_boundary_corrections` lists the precision required by each
centered boundary choice. Coherent-reduction construction remains explicit.

Current support
---------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Capability
     - CO₂-only
     - Linked CO₂/O₂
   * - Intended use
     - One CO₂ channel with a correlated positive retained state and coherent
       aggregation covariance.
     - CO₂ and O₂ channels with shared and tracer-specific retained states and
       cross-channel covariance.
   * - Public entry point
     - :func:`openghg_inversions.rhime.co2.run_co2` consumes a
       configured product request in Python or through model selection.
       Scientific likelihood choices select the matching inference implementation.
     - :func:`openghg_inversions.rhime.co2.run_rhime_co2_o2_from_prepared_inputs`
       and the matched fixed-OU
       :func:`~openghg_inversions.rhime.co2.run_rhime_co2_o2_cached_sigma_from_prepared_inputs`.
       A complete ``run_rhime_co2_o2`` entry point is not available.
   * - Acquisition and preparation
     - :func:`openghg_inversions.rhime.co2.prepare_co2_inputs` combines
       canonical RHIME observations and metadata with one coherent reduction
       in a dedicated
       :class:`~openghg_inversions.rhime.co2.Co2PreparedInputs` artifact.
       Configured ``[data.acquisition]`` instead acquires
       continuous-surface data from OpenGHG and builds the preparation with its
       affine companion; see :ref:`co2-configured-preparation`.
     - :func:`openghg_inversions.rhime.co2.prepare_co2_o2_inputs` gathers
       caller-supplied, channel-native prepared arrays; it does not acquire
       OpenGHG data. :ref:`Save and replay linked prepared inputs
       <linked-prepared-replay>` describes NetCDF/Zarr persistence, including
       optional labelled independent errors.
   * - Configuration
     - TOML selects the likelihood, priors and baseline choices for ``run_co2``.
       Full and shared saved operations resolve their own applicable choices.
     - A packaged TOML template configures linked saved phases. The direct
       Python runners retain their separate configuration resolver.
   * - Fixed-OU mismatch
     - Fixed tau and fixed or inferred site amplitudes. Both automatically use
       the matched cached quadratic sampler; fixed amplitudes build the
       quadratic once and sample only the states.
     - Fixed tau and fixed or inferred amplitudes by species/site, preserving
       cross-channel aggregation covariance. The matched cached sampler
       updates all active affine coefficients; fixed amplitudes build its
       quadratic once. Inferred amplitudes require the same channel units.
   * - Boundary conditions and offsets
     - Model configuration can select prepared ``H_bc``
       boundary sensitivity and add global, site, or site-by-period offsets.
     - Channel-labelled boundary sensitivities, priors and activity, plus
       independent global, site, or site-by-period offsets (same-unit channels).
   * - Prediction
     - Native PyMC prior/posterior observation draws; fixed-OU recipes expose
       a joint log likelihood, including the matched cached-sigma recipe.
     - Native PyMC prior/posterior observation draws; fixed-OU recipes expose
       a joint log likelihood, preserving cross-channel covariance with the
       matched cached sampler.
   * - Staged workflow
     - ``--model co2`` phases consume one preparation or sample manifest for
       every supported likelihood, including inferred fixed OU.
     - ``--model co2_o2`` phases consume one preparation or sample manifest
       for the same-unit joint model; see `Staged linked CO₂/O₂ commands`_.
   * - Outputs and postprocessing
     - Scientific operation composition retains an annotated xarray
       ``DataTree``. Configured execution returns
       ``Co2Output`` with its trace,
       in-memory products and requested file paths.
       :ref:`Conditional native-flux and country summaries
       <co2-affine-flux-summaries>` are available from a bound affine artifact;
       staged basic, concentration, conditional native-flux and country products
       are available, with supported PARIS exports.
     - Direct runners return an annotated xarray ``DataTree``. Saved replay
       returns ``Co2O2Output`` with channel components, predictions, residuals,
       shared state scaling and separate CO2/O2 products. Supported PARIS
       concentration and conditional bucket-native products are available.
   * - Validation and acceptance
     - Coherent preparation, dedicated serialization, model construction,
       configuration resolution, replay, provenance, and cached-sampler
       behavior have automated regression tests, including installed CLI stage sequences. Scientist acceptance remains future work.
     - Preparation, graph construction, mixed-unit metadata, replay, and
       provenance have automated regression tests. Configuration currently
       limits linked replay to one shared concentration-unit label. Production
       scientist acceptance remains future work.

Prerequisites
-------------

Readers should already understand labelled xarray state and observation
dimensions, the distinction between native and retained state, and covariance
in the observation likelihood. The shared pages on :doc:`grouped basis layouts
<grouped_basis_layout>`, :doc:`native covariance <native_covariance>`, and
:doc:`coherent reduction <coherent_reduction>` provide that background without
making those concepts specific to CO₂.

The family page records present software support, not evidence that a selected
recipe is scientifically suitable for a particular inversion. Remaining
scientist acceptance is tracked in `OPE-79
<https://linear.app/openghg-inversions/issue/OPE-79>`_. The CO₂ commands reuse
the TOML configuration boundary and prepared-input scientific operations.

The CO2-only handoff is intentionally separate from both the generic
``PreparedInputs`` boundary and the linked CO2/O2 preparation contract.
It does not add coherent-reduction or aggregation-error options to the
standard and multisector runners.

:doc:`co2_models` describes the CO₂ and linked recipes. To select and
configure multiplicative or additive boundary corrections for them, follow
:doc:`co2_boundary_corrections`.

.. toctree::
   :maxdepth: 1

   co2_models
   co2_boundary_corrections

Staged CO₂ commands
-------------------

CO₂ starts from one of three inputs: configured acquisition
(``[data.acquisition]``; see :ref:`co2-configured-preparation`);
canonical scientific inputs with a coherent reduction; or an existing
:class:`~openghg_inversions.rhime.co2.Co2PreparedInputs` artifact. Configured
acquisition retrieves OpenGHG data and reduces the configured native prior; CO₂
never infers a coherent reduction from a gas name.
``run_co2`` prepares or loads inputs, explicitly materializes the
selected scientific arrays, constructs the model, samples, then
calculates and writes requested products. Full execution uses no manifests and
keeps a new preparation and its affine companion in memory; only staged
``prepare`` saves a reusable pair.
Direct scientific callers can compose materialization, model construction,
sampling and trace annotation explicitly; see :doc:`co2_models`.

Saved phases call those same scientific operations. ``prepare`` either builds
a new preparation from ``[data.acquisition]`` (see
:ref:`co2-configured-preparation`) or references an existing numerical artifact
and its optional affine companion in place; keep imported files available for
later operations. Python callers can also prepare from canonical inputs and a
coherent reduction. A new
prepared/affine pair is saved with the existing codecs and checked by the affine
loader before its manifest is written. Imported pairs retain their numerical
association. Both routes retain source labels, grids and projection meaning.

Record original requested dates and domain explicitly. Filtering can remove
observations at both edges, so retained observation extrema cannot supply the
original request. Missing imported facts fail clearly; supply
``data.start_date``, ``end_date`` and ``domain``, or retain those facts
in preparation provenance. Sites and averaging periods come from the retained
numerical preparation.

A TOML configuration can contain:

.. code-block:: toml

   format_version = 1
   recipe = "co2"

   [data]
   path = "prepared-co2.nc"
   start_date = "2020-01-01"
   end_date = "2020-02-01"
   domain = "EUROPE"

   [likelihood]
   kind = "additive_sigma"
   sigma_prior = { pdf = "halfnormal", sigma = 1.0 }

   [sampling]
   draws = 1000
   tune = 1000
   chains = 4
   random_seed = 12345
   sample_prior_predictive = 100
   sample_posterior_predictive = true

   [outputs]
   output_format = "basic"
   output_name = "co2"

Configured execution from prepared inputs writes the selected products:

.. code-block:: bash

   rhime run --model co2 -c co2.toml --output-path run/full

To infer independent site amplitudes with fixed OU correlation, replace the
likelihood table with:

.. code-block:: toml

   [likelihood]
   kind = "fixed_ou"
   tau_hours = 24.0
   site_amplitude_prior = { pdf = "gamma", alpha = 2.0, beta = 3.0 }

``run_co2`` selects the matched cached update automatically. Configure draw
counts, tuning length, chains and seed in ``sampling``; do not specify
``nuts_sampler``. Additive sigma uses NumPyro; site sigma, scalar sigma and
fixed-amplitude OU use PyMC. The :doc:`inference policy table <co2_models>`
explains which choices are technical requirements and which are defaults.
Inferred-OU tuning belongs to ``sampling.sigma_target_accept`` and
``sampling.state_target_accept``. Fixed-amplitude OU uses the same cached
sampler without the amplitude step; ``sampling.state_target_accept`` or
``sampling.target_accept`` tunes its state step. Saved Python sampling takes
the same ``sampling`` mapping as the full configuration.

The configured ``rhime run --model co2`` CLI route uses
``run_co2`` and writes requested products. Python
``rhime.run(model="co2", config_file="co2.toml")`` selects the same configured
runner and returns ``Co2Output``. Replace ``data.path`` with the shared input
choices and the ``[data.acquisition]`` and ``[data.preparation]`` tables to
retrieve and reduce native inputs in the same run. See
:ref:`co2-configured-preparation`.

Alternatively, save preparation and inference separately:

.. code-block:: bash

   rhime prepare --model co2 -c co2.toml --output-dir run/prepare
   rhime prior-predictive --model co2 -c co2.toml \
     --preparation-manifest run/prepare/prepare-manifest.json \
     --draws 100 --strict --output-dir run/prior
   rhime sample --model co2 -c co2.toml \
     --preparation-manifest run/prepare/prepare-manifest.json \
     --output-dir run/sample
   rhime diagnose --posterior run/sample/posterior.nc \
     --sample-manifest run/sample/sample-manifest.json \
     --strict --output-dir run/diagnose
   rhime postprocess --model co2 -c co2.toml \
     --sample-manifest run/sample/sample-manifest.json \
     --output-dir run/postprocess

``prepare`` and ``sample`` each print one absolute manifest path.
Sampling needs only that preparation manifest and current inference choices;
postprocessing needs only the sample manifest and current output choices.
Separate ``--prepared-inputs`` or ``--posterior`` arguments are not accepted on
these scientific phases. Each phase resolves its own configuration
sections; prior readiness requires no posterior sampler or final-product choices.
Relative configuration paths resolve from the invocation working directory.
Manifest references resolve relative to their declaring manifest; absolute
shared-cache references are also supported. Keep manifests and their dependencies.

Compatible BC/offset priors and supported mismatch changes can sample the same
preparation into another destination. Per-site model mappings validate every
supplied value, including values for dropped sites, require retained-site
coverage, then select retained labels. Fixed sigma is nonnegative;
OU time scales are positive. Defining native priors, covariance, operators and
projections determine coherent preparation and require a coherent new preparation
when changed. Full-configuration equality and callable representations do not
decide scientific compatibility.

Replay loads saved trace roles, inference provenance and affine associations.
It performs no acquisition, preparation, model construction or inference, and
returns ``Co2Output`` without a live sampler. Missing descriptive facts remain
unavailable. Trace and sample records retain the actual algorithm and effective
target-accept settings, including whether the matched state step ran. Ordinary
sampling without an explicit ``target_accept`` delegates to ``pm.sample`` and
records ``target_accept_source="pm.sample_default"`` rather than assuming a
numerical default. Replay preserves this marker.
Records include package version and Git revision/checkout status
when available; unavailable VCS facts are ``null`` and do not prevent execution.

``prior-predictive --strict`` exits unsuccessfully for a failed readiness check;
unknown checks retain their existing meaning. Invalid returned predictive
evidence produces a failed report and retains applicable predictive artifacts.
CO₂ execution errors propagate before creating the readiness destination.
``diagnose`` assesses the supplied posterior independently of construction;
``--strict`` exits unsuccessfully when an available convergence threshold fails.
A short smoke test is not evidence of convergence.

Conditional native-flux and country products require prior and posterior
``flux_scale`` draws and a companion bound to the preparation used for inference.
Enable ``sampling.sample_prior_predictive`` to retain prior draws. Missing
required draws or incompatible affine inputs fail before product writing. The
companion belongs to preparation; country masks are current reporting choices:

.. code-block:: toml

   [data]
   # Alongside the prepared path, requested dates and domain above:
   reconstruction_path = "co2-affine.nc"

   [outputs]
   output_format = "basic"
   country_file = "countries.nc"

The affine artifact APIs are described under :ref:`co2-affine-flux-summaries`.
Sample replay uses the saved companion; later output choices cannot replace its
scientific meaning. Native sources retain their identities; when reporting
sectors differ, supply an explicit ``outputs.source_to_sector`` mapping.
Source sums and sector transforms precede uncertainty statistics. Every
native-flux and country product records its ``uncertainty_scope``, which has
one of two values:

``retained_state_conditional``
   The spread of ``Q m + D (alpha - Pi m)`` only. The unresolved native state
   is left out, so country totals miss its mean update and most of its
   variance where retained regions cross country borders. Native-grid flux
   products always have this scope.
``complete_native``
   Country totals that add, for each posterior draw, the conditional mean
   and one conditional draw of the unresolved native state (prior draws add
   its prior variance). With a Gaussian retained state and the exact ``A``
   they are the native-grid posterior of each country total for any
   retained partition.

Country products are ``complete_native`` only when the preparation saved the
country functional products; otherwise they stay
``retained_state_conditional``. ``Co2Output.output_metadata`` records
``country_uncertainty_scope`` beside the native ``uncertainty_scope``.
Complete country outputs require all of the following at preparation:

- Reduce with country functionals:
  ``reduce_native_gaussian(..., functionals=co2_flux_country_functionals(flux, countries),
  functional_dim="country_functional")``. Use the signed reference flux the
  affine companion will carry, and a country file that covers every country
  you will report. Replay may report any subset of the prepared countries.
- Prepare with ``aggregation_error_rank=None``. The products use the exact
  unresolved covariance, so the artifact and the fit must use the exact dense
  ``A``; a low-rank artifact with products is rejected.
- Use the full-restriction reduction. Its ``alpha_prior_covariance`` and ``H``
  must be the reduction's own ``C_alpha`` and ``H_alpha``. The artifact
  records the reduction's native identity and recomputes its
  ``reduction_identity`` from that and the stored ``C_alpha``, ``H_alpha``
  and ``A``; the products' identity must equal it when the artifact is built
  and again on load.

At replay, the fit must use the additive-sigma, site-sigma or fixed-OU
likelihood, and its trace must record the ``<flux_scale>_is_active`` mask
(traces fitted before this was recorded for all-active fits must be fitted
again). Other likelihoods raise an error rather than reporting complete
totals. Country outputs record the ``A`` and noise model used in
``unresolved_conditioning`` (JSON). Conditioning raises if it would have to
clip a conditional-covariance eigenvalue beyond roundoff.
Details are in the "Complete native functionals" section of the
coherent-reduction guide.

``Co2Output`` borrows the preparation and complete annotated trace DataTree,
retaining separate prior, posterior, predictive and diagnostic groups with
their own coordinates. CO2 retains the original requested window, optional
bound affine reconstruction, in-memory products and descriptive provenance.
It carries no writing policy or live sampler field. Concentration products
deliberately use a derived Dataset with separate prior sample axes; this does not
flatten the original trace.

Pass :class:`openghg_inversions.rhime.co2.co2_outputs.Co2OutputOptions` to
calculation and export operations. Its CO₂ fields are
``output_format`` (``none``, ``basic`` or ``paris``), ``output_path``,
``output_name``, ``save_trace``, ``country_file`` and
``paris_postprocessing_kwargs``. Naming uses the RHIME convention. Reporting
``source_to_sector`` mappings are current product choices, separate from saved
inference. Standard inversion-output flags and naming options are not accepted.
Direct product callers first use
:func:`~openghg_inversions.rhime.co2.co2_outputs.validate_co2_product_request`,
which checks the selected products and loads compatible reporting masks once;
calculation reuses those resolved reporting inputs.
Supported products are basic summaries, concentration components
and conditional native/country summaries. A later ``output_format = "paris"``
request writes supported concentration and flux products from the same samples;
it requires the bound companion and an explicit country file. PARIS supports the
latest templates, means, native grids and midpoint flux timestamps. ``inv_out``,
legacy formats and unsupported PARIS options fail before product writing.
See :download:`co2_handoffs.py <../../examples/co2_handoffs.py>` for real
coherent preparation, filtering at both edges, full/saved comparison and signed
affine products. ``Co2Output`` retains the conditional affine meaning; a standard
multiplicative ``InversionOutput`` cannot represent that reconstruction.

Linked boundary
~~~~~~~~~~~~~~~

Linked CO₂/O₂ uses its own joint handoffs below; nested workflows are outside
these CO₂ commands.


.. _linked-staged-commands:

Staged linked CO₂/O₂ commands
-----------------------------

``--model co2_o2`` selects one joint model with shared GPP/TER/fossil states,
separate ocean states and cross-channel aggregation covariance. The CO₂ and
O₂ observations can have different lengths, sites and times. Prepare their
scientific arrays with
:func:`openghg_inversions.rhime.co2.prepare_co2_o2_inputs`, then save the
:class:`~openghg_inversions.rhime.co2.Co2O2PreparedInputs` artifact to NetCDF
or Zarr. Product discovery and campaign policy belong to the caller.

To prepare them from native responses instead, use
:func:`~openghg_inversions.rhime.co2.co2_o2_native_preparation.prepare_multisource_native_co2_o2_inputs`.
It takes each tracer's observations and native per-source responses, a
per-source basis, and the per-source native priors of the configured CO₂
route (:class:`~openghg_inversions.rhime.co2.configuration.Co2MultiSourceNativePrior`,
including ``marginal`` and ``latent_correlation_floor``). It also takes an
explicit map from each native source to its retained ``(source,
tracer_scope)``. One coherent reduction over both tracers' rows gives the
retained prior, both effective sensitivities and the joint unresolved
covariance with its CO₂/O₂ cross block.

The source states encode two different scientific choices:

- **Land and fossil sources are shared.** GPP, TER and fossil fuel are scoped
  ``"shared"``: one scaling field multiplies both the source's CO₂ prior flux
  map and its O₂ prior flux map. OpenGHG Inversions applies no O₂:CO₂
  oxidative ratio itself. The O₂ flux maps you supply (for example the
  verification-games O₂ fluxes) must already have the oxidative ratio built
  in, and the O₂ responses must therefore contain each source's signed O₂
  flux. Supplying an oxidative ratio to apply to the CO₂ flux instead is a
  planned follow-up
  (`#1148 <https://github.com/openghg/openghg_inversions/issues/1148>`_).
- **Ocean CO₂ and ocean O₂ are separate, independent sources.** They are
  scoped ``"co2"`` and ``"o2"``, each has its own prior, they are
  uncorrelated, and nothing is copied from one to the other. The air–sea
  exchanges are driven by different processes. Ocean CO₂ exchange is buffered
  by seawater carbonate chemistry, so the air–sea CO₂ flux is not a simple
  function of the O₂ flux. Ocean O₂ exchange is driven mainly by
  partial-pressure gradients and solubility, which is largely controlled by
  temperature, together with biology and ventilation. A fixed ratio would
  wrongly couple them.

``rhime prepare --model co2_o2`` builds this preparation from configuration when
``[data]`` has build tables instead of ``path``. The layout is the CO₂ route's
``[data]`` layout (see :ref:`co2-configured-preparation`). A tracer's own
options sit in a ``co2`` or ``o2`` subtable of the table where the CO₂ route
keeps them: flux sources in ``[data.<channel>]``, acquisition in
``[data.acquisition.<channel>]`` and ``use_bc``, ``filters`` and
``averaging_error`` in ``[data.preparation.<channel>]``. ``source_states`` is
linked-only and sits in ``[data.preparation]``. Every modelling choice is
explicit, and nothing is inherited between tracers or between the two ocean
sources:

.. code-block:: toml

   [data]
   start_date = "2021-07-01"
   end_date = "2021-08-01"
   domain = "EUROPE"

   [data.co2]
   flux_sources = ["co2_gpp", "co2_ter", "co2_ff", "co2_ocean"]
   [data.o2]
   flux_sources = ["o2_gpp", "o2_ter", "o2_ff", "o2_ocean"]   # signed O₂ fluxes

   # One complete table per tracer, with the keys of the CO₂ route's
   # [data.acquisition]; sites and times may differ.
   [data.acquisition.co2]
   # sites, inlet, averaging_period, surface_transport, boundary_reference, ...
   [data.acquisition.o2]

   [data.preparation.co2]   # optional: use_bc, filters, averaging_error
   [data.preparation.o2]

   [data.preparation.basis]
   partition_path = "partition.nc"   # one layer per native source on `source`

   [data.preparation.native_prior]       # the CO₂ route's per-source table
   restriction = "absolute_flux_weighted_mean"
   [data.preparation.native_prior.sources.gpp]
   sigma = 0.5
   marginal = "weibull"
   # ... ter, ff
   [data.preparation.native_prior.sources.co2_ocean]
   sigma = 0.6
   [data.preparation.native_prior.sources.o2_ocean]
   sigma = 0.8

   [data.preparation.source_states.gpp]
   source = "gpp"
   tracer_scope = "shared"
   co2_flux_source = "co2_gpp"
   o2_flux_source = "o2_gpp"
   # flux_tracer = "o2"   # optional; shared sources are weighted by CO2 by default
   # ... ter, ff
   [data.preparation.source_states.co2_ocean]
   source = "ocean"
   tracer_scope = "co2"
   co2_flux_source = "co2_ocean"
   [data.preparation.source_states.o2_ocean]
   source = "ocean"
   tracer_scope = "o2"
   o2_flux_source = "o2_ocean"

- ``source_states`` must map every acquired flux source of each tracer exactly
  once. A shared native source scales both its CO₂ flux source and its O₂ flux
  source.
- ``flux_tracer`` picks which of a shared source's two prior flux maps
  weights it: ``"co2"`` (the default) or ``"o2"``. A shared state has a CO₂
  prior flux map and an O₂ prior flux map, the latter with the oxidative ratio
  built in. The flux-weighted restriction
  (``restriction = "absolute_flux_weighted_mean"``) and amplitude calibration
  of a source without ``sigma`` each need one map to weight by. The retained
  state is then the CO₂-flux-weighted regional mean scaling, and the O₂ rows
  use the same states; where the built-in ratio varies within a region, the
  O₂ signal the states cannot represent goes into the joint aggregation error.
  Setting ``"o2"`` changes the shared states' prior weights. Once an oxidative
  ratio can be supplied and applied to the CO₂ flux
  (`#1148 <https://github.com/openghg/openghg_inversions/issues/1148>`_), the
  option will no longer be needed. Tracer-scoped sources, such as the two
  ocean sources, are weighted by their own tracer's flux and do not accept
  ``flux_tracer``. For configured native priors, the inventory averaging window
  starts with the interval covering the inversion start. Earlier inventory
  intervals can still supply transport.
- Each channel's boundary representation follows its
  ``[channels.<channel>.boundary]`` choice, or
  ``data.preparation.boundary_representation``.
- This native acquisition route requires ppm-scale mole fractions. Import
  a prepared artifact for a declared per-meg δ(O₂/N₂) channel.
- The joint aggregation error is stored dense, so ``aggregation_error_rank`` is
  not accepted.

Linked temporal aggregation error
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``data.preparation.temporal_aggregation_stdev`` to a positive fractional
standard deviation to add unresolved hourly flux error to the joint spatial
aggregation covariance. For each shared source, add a negative
``temporal_o2_loading`` to its existing
``data.preparation.source_states.<source>`` table. The loading is a fixed
molar ratio for the hourly innovations. The ordinary forward responses still
use the supplied signed inventories.

The shared innovation scale comes from the CO₂ source's hourly inventory RMS
for each grid cell and emission month. The O₂ channel sees the same centred
innovation multiplied by its declared loading. Each ocean source uses its own
inventory and contributes only to its own tracer. The resolved transport uses
up to 24 hourly footprint ages and requires one native release per retained bin
and complete hourly inventory coverage for every contributing emission month.
The resulting temporal covariance is combined with the spatial covariance
before the prepared artifact is saved.

The packaged ``co2_o2.toml`` template configures these saved phases. It has no
``variant`` selector. A minimal request using the saved independent-error vector
is:

.. code-block:: toml

   format_version = 1
   recipe = "co2_o2"

   [data]
   path = "linked-inputs.nc"
   start_date = "2020-01-01"
   end_date = "2020-02-01"
   domain = "EUROPE"

   [channels.co2]
   units = "ppm"

   [channels.o2]
   units = "ppm"

   [sampling]
   draws = 1000
   tune = 1000
   chains = 4
   nuts_sampler = "pymc"
   random_seed = 12345
   sample_prior_predictive = 100
   sample_posterior_predictive = true

   [outputs]
   output_format = "basic"
   output_name = "linked"
   save_concentrations = true

Configured channel labels must match the imported artifact. O2 mole fractions
use the CO₂ unit and numerical scale. CO₂ ppm with ``delta(O2/N2)`` O2 in per
meg is supported when the artifact declares that observable:

A per-meg O2 channel is declared, not inferred from its unit label: preparation
provenance must hold an ``o2_observable`` record from
:class:`~openghg_inversions.inversion_data.o2n2.DeltaO2N2Declaration`, giving
the reference O2/N2 ratio, its source and the per-meg unit label, and
optionally the N2 policy and the observations' calibration scale. The same
fields can instead be attributes on the O2 observations passed to
``prepare_co2_o2_inputs``: ``observable = "delta_o2_n2"``,
``delta_o2_n2_reference_ratio``, ``delta_o2_n2_reference_ratio_source``,
``delta_o2_n2_n2_policy`` and ``delta_o2_n2_scale``. Preparation stores the
declaration in provenance, so later steps do not depend on attributes
surviving; when both routes are given they must agree. The reference ratio is
never defaulted, and a declaration without one is rejected. The rows,
errors and covariance blocks must already be in per meg; OpenGHG Inversions
does not apply the transform. Configure ``channels.o2.observable =
"delta_o2_n2"`` and ``channels.o2.units`` equal to the declared label. CO2
stays a mole fraction. Undeclared per-meg or delta labels are rejected, because
unit parsers otherwise read ``"per meg"`` as 1e-6 mol/mol. The shared
mole-fraction parser used by surface preparation and reporting rejects
ratio-anomaly labels (per meg, per mil, ``‰``) for the same reason.

Mixed channel units (for example ppm CO2 with per-meg O2) support the
fixed-error likelihood and fixed OU. Fixed OU amplitudes must then be a
mapping keyed by species and site (``"co2:MHD"``, ``"o2:MHD"``), each value in
its own channel's units; a nonzero scalar amplitude is rejected because it
would mean different things on each channel. Inferred OU amplitudes and
fitted linked boundary corrections still require common channel units, so a
per-meg run uses fixed amplitudes and no linked boundaries.

With the current PyMC 6/Numba backend, native multivariate-normal predictive
draws require ``floatX=float64`` in ``PYTENSOR_FLAGS`` before starting Python or
the CLI. Its float32 random implementation currently fails during compilation;
the workflow below is checked with float64. If ``PYTENSOR_FLAGS`` is unset:

.. code-block:: bash

   export PYTENSOR_FLAGS=floatX=float64

If flags are already set, retain the other entries and add or replace the
``floatX`` entry with ``floatX=float64``. The application does not override an
explicit precision choice.

The default likelihood combines saved independent errors and the complete
joint aggregation covariance once. Alternatively configure
``likelihood.kind = "fixed_ou"`` with positive ``tau_hours`` and nonnegative
``fixed_site_amplitudes``. Linked OU mappings use ``"co2:MHD"`` and
``"o2:MHD"`` species/site keys. The installed route supports fixed OU
amplitudes, requires PyMC for OU sampling, and samples them with the cached
fixed-OU sampler (quadratic built once, state NUTS only). Configured inferred
OU amplitudes remain separate work; existing direct Python runners retain
that interface.

.. code-block:: bash

   rhime prepare --model co2_o2 -c co2_o2.toml --output-dir run/prepare
   rhime prior-predictive --model co2_o2 -c co2_o2.toml \
     --preparation-manifest run/prepare/prepare-manifest.json \
     --draws 100 --strict --output-dir run/prior
   rhime sample --model co2_o2 -c co2_o2.toml \
     --preparation-manifest run/prepare/prepare-manifest.json \
     --output-dir run/sample
   rhime diagnose --sample-manifest run/sample/sample-manifest.json \
     --output-dir run/diagnose
   rhime postprocess --model co2_o2 -c co2_o2.toml \
     --sample-manifest run/sample/sample-manifest.json \
     --output-dir run/products

Preparation references the imported artifact in place. Retain it with the
manifests. Requested dates/domain must be explicit or present in preparation
provenance; they are preserved independently of retained observation times.
Sampling and prior checks consume current channel/likelihood settings;
postprocessing consumes current output settings without loading model or
sampler choices. Relative configuration paths use the invocation directory;
manifest references use the declaring manifest's directory. Replacing a
preparation invalidates samples associated with its previous generation.

Python callers can use
:mod:`openghg_inversions.rhime.co2.co2_o2_handoffs` to save an in-memory
preparation, sample from it, and replay products. ``load_samples`` and
``postprocess`` return a borrowed ``Co2O2Output`` retaining the full joint
trace, preparation, requested window and recorded inference provenance. Replay
constructs no model or sampler. Channel products preserve shared draw labels;
keep the joint posterior for cross-channel uncertainty calculations.

``basic`` produces per-channel component summaries and shared retained-state draws;
``save_concentrations`` also exports component draws. Contributions retain
GPP/TER/fossil, channel ocean, coherent intercept and optional boundary/offset
meaning. Mean residuals use observed minus modelled concentrations. Observation
predictions are included only when the corresponding predictive draws were
saved; replay does not manufacture them.

``output_format="none"`` suppresses derived products while still honoring an
explicit ``save_trace`` path (or ``save_trace=true`` with ``output_path``).
Trace destinations must not overlap referenced artifacts or derived product
paths, including Zarr directories containing those files.

``paris`` requires prior draws and produces separate CO₂/O₂ concentration
products. Optional ``native_flux_bases`` and ``country_file`` use the existing
conditional single-source bucket flux support, with its tracer exclusions;
see :ref:`linked-prepared-replay` and the linked PARIS section in
:doc:`co2_models`. ``none`` suppresses products. Output validation and product
calculation precede file writing.

A self-contained synthetic example uses unequal axes and nonzero cross
covariance without a private data store:

.. code-block:: bash

   python -m examples.co2_o2_handoffs /tmp/co2-o2-handoffs

Its short chains exercise persistence, prediction and replay, and do not
establish convergence or scientific acceptance.
