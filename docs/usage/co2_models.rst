CO₂ model recipes
=================

This page describes the scientific graphs and current prepared-input execution
seams for the CO₂-only and linked CO₂/O₂ recipes. Start with the
:doc:`CO₂ model family <co2_model_family>` support matrix before using these
interfaces.

The retained flux state is sampled from a correlated prior with a marginal
family per state; see :doc:`flux_prior`.

.. _co2-only-model:

CO2 coherent-reduction model
----------------------------

The public :func:`openghg_inversions.rhime.build_co2_model` recipe
consumes the labelled products of a coherent state reduction. Let
``H_alpha`` be the retained-state sensitivity, ``m_alpha`` and ``C_alpha`` its
arithmetic prior mean and covariance, and ``b_fixed`` the fixed affine prior
contribution. The core retained-state terms are

.. math::

   x &\sim \operatorname{LogNormalMoments}(m_\alpha, C_\alpha), \\
   \mathtt{co2\_flux\_contribution} &= b_{fixed} + H_\alpha x, \\
   \mathtt{modelled\_concentration}
      &= \mathtt{co2\_flux\_contribution} + \mu_{bc} + \mathtt{offset}.

The boundary and offset terms in the last line are optional. When either is
omitted, it is also omitted from the sum.

The covariance projection identities in this reduction are exact for a
jointly Gaussian native state. The builder reuses the resulting arithmetic
moments for a correlated LogNormal positive state, which is a moment-matched
approximation rather than an exact marginalization of a LogNormal native
state. The positivity constraint and the suitability of that approximation
therefore require separate scientific justification.

The affine term is part of coherent prior closure; it is not an atmospheric
boundary condition. An explicit state-activity policy omits inactive elements
from the sampled correlated vector while restoring their exact fixed values
in the full public ``flux_scaling`` vector and in ``co2_flux_contribution``.

The CO2 likelihood uses the aggregation covariance selected from prepared inputs
as an explicit :class:`~openghg_inversions.observation_error.ObservationCovariance`.
With reported observation standard deviation
``s_y``, optional known mismatch ``s_fixed``, and optional inferred additive
mismatch ``sigma``, its covariance is

.. math::

   R = C_{agg} + M + \operatorname{diag}
       (s_y^2 + s_{fixed}^2 + \sigma^2).

The default is :math:`M=0`. With :doc:`outer-flux marginalisation
<atmospheric_baseline>`, :math:`M` is the observation-space covariance from the
selected outer states. With marginalisation, the additive-sigma trace records
the combined fixed term :math:`C_{agg}+M` as ``fixed_observation_covariance`` or as
``fixed_observation_factor`` and ``fixed_observation_diagonal_variance``.
``fixed_observation_marginal_variance`` gives its diagonal. Custom CO2
likelihoods receive the combined fixed term through the ``aggregation_error`` keyword.

The lower-level builder adds inferred ``sigma`` only when the caller supplies a
``sigma_alignment``. The scientific construction operation
:func:`~openghg_inversions.rhime.co2.co2_runner.build_co2_from_materialized`
creates a site-specific alignment over one shared time period by
default, and uses an independent HalfNormal prior with ``sigma=1.0`` in the
observations' concentration units unless ``sigma_prior`` overrides it. Override
``sigma_prior`` when that scale is inappropriate for the observation units or
scientific application. Set ``no_model_error=True`` to disable this inferred
term.
Configured execution selects these options through the ``likelihood``
section, including ``sigma_prior`` and ``no_model_error``.

The CO₂ runner does not consume ``min_error`` or apply a minimum-error floor.
Other recipes and components own their own floor settings; for example, the
standard additive-sigma likelihood can opt into ``min_error`` explicitly.
OpenGHG Inversions does not default ``s_fixed`` to 1 ppm. The
Verification Games fixed-only policy passes ``fixed_model_mismatch=1.0`` and
``no_model_error=True`` visibly. A runnable CO2 configuration and resolver are
described below. The :doc:`CO₂ model family <co2_model_family>` guide shows
installed staged commands and supported outputs; broader scientific acceptance
remains tracked in `OPE-79 <https://linear.app/openghg-inversions/issue/OPE-79>`_.

For the matched fixed-tau Ornstein--Uhlenbeck (OU) likelihood with independently
inferred site amplitudes, configure ``likelihood.kind = "fixed_ou"`` and
``site_amplitude_prior``. ``run_co2`` automatically selects the
:ref:`matched cached implementation <co2-cached-sigma-recipe>`.

.. _co2-grouped-states:

CO2 grouped inner and outer states
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Same-grid inner and outer fluxes use one ordinary retained state and one
``co2_sensitivity``. Their geography is labelled metadata, not a second model
component. The state axis retains ``basis_group``, ``basis_partition``, and
``region_in_partition`` coordinates; select ``basis_group == "outer"`` rather
than inferring outer entries from integer ranges or positions.

Fixed versus inferred outer entries use the ordinary
:class:`~openghg_inversions.models.StateActivity` contract. To preserve the
fixed-at-one behavior, pass
``StateActivity(fixed_groups=("outer",), fixed_value=1.0)``. Leaving the outer
group active infers those entries with the same correlated LogNormal state as
the inner entries. Exact-zero sensitivity pruning composes with either policy.

The builder accepts one prepared
:class:`~openghg_inversions.correlated_state.CorrelatedPrior` over the
complete ordered state. Group-specific arithmetic moments must be aligned and
assembled before graph construction. A full prior may contain inner/outer
cross-covariance; it remains part of that one prior and is not also added to
the observation covariance.

``co2_flux_contribution`` contains the complete flux prediction. The model does
not construct separate inner or outer terms. Exact-zero columns are pruned from
the model's stored ``co2_sensitivity`` and use a retained-state dimension,
while ``flux_scaling`` preserves the complete labelled state. To reconstruct a
complete inner or outer view, select matching ``basis_group`` entries from the
original prepared ``H`` and ``flux_scaling``. Do not multiply the full state by
the pruned model-data variable unless an explicit retained-to-full mapping is
also applied.

With optional boundary conditions and offset present, the likelihood mean is

.. math::

   \mathtt{co2\_flux\_contribution}
   = \mathtt{fixed\_prior\_contribution}
   + H\,\mathtt{flux\_scaling},

.. math::

   \mathtt{modelled\_concentration}
   = \mathtt{co2\_flux\_contribution}
   + \mathtt{mu\_bc}
   + \mathtt{offset}.

An output may report a composite baseline by reconstructing the outer flux view
and adding it to ``mu_bc + offset``. This is an output policy only: boundary
conditions, offsets, and outer flux remain distinct scientific terms. Sector
combinations are likewise a general state-grouping choice rather than an
outer-region model option.

Compose CO2 scientific operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The concrete model builder accepts explicit scientific arrays. For durable
:class:`~openghg_inversions.rhime.co2.Co2PreparedInputs`, scientific callers can
compose :func:`~openghg_inversions.rhime.co2.co2_runner.materialize_co2_inputs`,
:func:`~openghg_inversions.rhime.co2.co2_runner.build_co2_from_materialized`,
:func:`~openghg_inversions.rhime.sampling.sample_rhime_model` and
:func:`~openghg_inversions.rhime.co2.annotate_co2_trace` to retain the annotated
inference ``DataTree`` directly. The example below shows these visible steps.
Configured callers use :func:`~openghg_inversions.rhime.co2.run_co2`, which
returns a scientific view with the trace and requested products.

The artifact owns whether aggregation error is stored as an exact dense
covariance or a low-rank-plus-diagonal (LRPD) approximation. A prepared
``fixed_model_mismatch`` is preserved when the construction option is ``None``;
an explicit scalar or labelled vector overrides it. Materialization selects
related inputs and enabled priors together; eager construction forms the complete
retained prior from the prepared arithmetic mean and covariance and forwards the
prepared activity policy. Persist traces with
:func:`openghg_inversions.serialization.save_trace`, which preserves their
groups and observation/state MultiIndexes. Product replay uses saved scientific
meaning without repeating construction or sampling.

Pass a boundary choice such as ``boundary=MultiplicativeChoice(prior)`` (from
:mod:`openghg_inversions.models.boundary`) to add the boundary contribution;
the runner binds it to the prepared ``H_bc`` or centered operands.
``[model.boundary]`` without a ``type`` is multiplicative and uses the default
scaling prior unless one is configured; see
:ref:`co2-boundary-corrections`.
Supplying ``offset_prior`` adds an offset. By default the offset has
one coefficient per site; ``offset_args`` can instead select a global offset
or site-by-period terms using ``per_site``, ``offset_freq``, and ``drop_first``.
The model derives period indicators from the observation time coordinate.
Boundary and offset contributions remain separate from
``co2_flux_contribution`` and are included in ``modelled_concentration``, the
likelihood, and sampled outputs.
The location and scale parameters in ``offset_prior`` use the observations'
concentration units.

Select a boundary correction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The CO2 recipes support multiplicative scaling of the boundary sensitivity
(``MultiplicativeChoice``) and centred additive concentration corrections
(``AdditiveChoice``): a constant correction to the boundary product over the
inversion window plus weighted region--period anomalies. Both are selected
with ``[model.boundary]`` (``[channels.<name>.boundary]`` for linked
recipes) or passed as ``boundary=`` in Python. Additive corrections require
native centered operands and, for weighted anomalies, averaging weights stored
at preparation. See :doc:`co2_boundary_corrections` for the configuration
task, :doc:`centered_boundary_conditions` for the operators and prior, and
:doc:`boundary_correction_structures` for the alternative correction
structures.

Configure prepared-input execution from TOML
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The CO2 family provides three installed TOML templates:
``co2.toml``, ``co2_fixed_ou.toml``, and ``co2_o2.toml``. Use
:func:`openghg_inversions.rhime.co2.co2_config_templates` to discover their
installed paths. Copy the closest template for a run; do not edit the installed
resource. The templates configure the existing prepared-input Python seams.
``co2_fixed_ou.toml`` configures ``run_co2`` with inferred fixed-OU amplitudes
and sampling-owned tuning controls.
The CO2-only templates also underpin ``--model co2`` staged commands; see
:doc:`co2_model_family` for the staged output table and complete command
sequence, including :ref:`linked saved phases <linked-staged-commands>`.
The packaged linked template and concrete linked configuration use the same
scientific choices without a ``variant`` selector.

:func:`openghg_inversions.rhime.co2.load_co2_family_config` reads TOML.
CO₂ uses :func:`~openghg_inversions.rhime.co2.run_co2` or the Python/CLI model
selector. Preparation, model, sampler and output values are resolved at their
concrete owners; saved sampling accepts decoded model/likelihood choices and a
separate ``sampling`` mapping. The model selects the backend and update.
``[data]`` either imports a saved preparation with ``path`` or, for
CO₂ only, builds one from configured acquisition; see
:ref:`co2-configured-preparation`.

Ordinary preparation and science use
:class:`~openghg_inversions.rhime.co2.Co2PreparationConfig` and
:class:`~openghg_inversions.rhime.co2.Co2ModelConfig`; linked execution uses
:class:`~openghg_inversions.rhime.co2.Co2O2PreparationConfig` and
:class:`~openghg_inversions.rhime.co2.Co2O2ModelConfig`.
Construct these with ``from_params`` after file loading and overrides. Each
owner reads only its active sections, owns ordinary containers, and borrows
numerical objects without copying or computing them. Parsing opens no scientific
artifacts and constructs neither a model nor a sampler.

``model.model_arguments()`` supplies ordinary scientific keywords;
``linked_model.bind(prepared)`` checks channel units and expands configured
independent errors over the joint observation axis at the scientific boundary.
Saved sampling and prior prediction also accept the concrete model owners.
Prior prediction reads only its science and optional random seed; unused MCMC
controls are ignored. Replay reads output choices and saved scientific meaning
without parsing current science or sampling controls. The former
``Co2O2RunSetup`` and ``resolve_co2_family_config`` interfaces have been removed.

For example, the CO2 TOML settings::

   format_version = 1
   recipe = "co2"

   [data]
   path = "co2-coherent-dense.zarr"
   start_date = "2020-01-01"
   end_date = "2020-02-01"
   domain = "EUROPE"

   [likelihood]
   kind = "additive_sigma"
   sigma_prior = { pdf = "halfnormal", sigma = 0.75 }

   [sampling]
   draws = 1000
   tune = 1000
   chains = 4

can execute through the canonical configured runner::

   from openghg_inversions.rhime.co2 import run_co2

   result = run_co2(config_file="my-co2.toml")
   idata = result.idata  # The complete annotated inference DataTree.

Configured CO₂ selects inference from the resolved scientific model using this
automatic policy:

.. list-table:: CO2 inference policy
   :header-rows: 1
   :widths: 25 30 45

   * - Likelihood
     - Backend and update
     - Reason
   * - ``additive_sigma``
     - NumPyro NUTS
     - All steps are NUTS and the model runs under JAX via NumPyro.
   * - ``site_sigma`` (fixed or inferred amplitudes)
     - PyMC NUTS
     - Conservative default; this likelihood does not inherently require PyMC.
   * - ``scalar_sigma``
     - PyMC NUTS
     - Conservative default; this likelihood does not inherently require PyMC.
   * - ``fixed_ou`` with fixed amplitudes
     - PyMC cached state NUTS (state quadratic built once)
     - Fixed amplitudes make the covariance factorization constant, so the
       matched cached sampler computes it once instead of on every gradient.
   * - ``fixed_ou`` with inferred amplitudes
     - PyMC cached amplitude update, then state NUTS when states exist
     - Requires the matched cache and ordered amplitude/state update.

Both fixed-OU choices use the matched cached sampler. The inferred-amplitude
path needs its custom cached amplitude update, and an ordered compound step when
states exist. Fixed amplitudes are its specialisation: there is no amplitude
step, the state-likelihood quadratic is built once for the fixed values and
never refreshed, and the compound step holds only the state NUTS step. A
fixed-amplitude model needs at least one active flux, boundary or offset state.
These require PyMC; NumPyro cannot execute the matched custom step.
Timing evidence does not cover PyMC's Numba mode or nutpie and does not establish
NumPyro as the fastest backend. Site/scalar choices remain conservative policy
choices. Configured execution exposes no backend selector.

This is a new explicit policy. Previously the packaged template selected NumPyro
regardless of a subsequent likelihood edit, while omitting the backend selected
PyMC. Configured CO₂ now rejects ``sampling.nuts_sampler``; remove that option
when migrating. ``draws``, ``tune``, ``chains`` and ``random_seed`` remain
configurable. Inferred OU uses ``sampling.sigma_target_accept`` (default 0.8)
and ``sampling.state_target_accept`` (default 0.9), each strictly between zero
and one. Fixed-amplitude OU has only the state step: it rejects
``sampling.sigma_target_accept`` and takes either
``sampling.state_target_accept`` or, as before the cached route, the generic
``sampling.target_accept`` (not both), defaulting to PyMC's 0.8. These tuning
controls are not likelihood options.
For example, replace the likelihood section with:

.. code-block:: toml

   [likelihood]
   kind = "fixed_ou"
   tau_hours = { MHD = 24.0, TAC = 18.0 }
   site_amplitude_prior = { pdf = "gamma", alpha = 2.0, beta = 3.0 }

The model can infer amplitudes even when every flux and baseline coefficient
is fixed. In that case the matched update has no state NUTS step.
Fixed flux with an active boundary or offset still requires the state step.
The trace and sample manifest record the actual algorithm and explicit
target-accept values alongside the sampling counts and backend. With ordinary
sampling, an omitted ``target_accept`` is passed through to ``pm.sample``; the
record stores ``target_accept_source="pm.sample_default"`` without inventing a
numeric value. Product replay retains that record without constructing a sampler.

Equivalently, ``rhime.run(model="co2", config_file="my-co2.toml")`` selects the
same runner. Output choices remain separate from the scientific trace.
``data.path``, ``data.reconstruction_path`` and
``likelihood.eigenbasis_path`` become ordinary ``pathlib.Path`` values.
Relative values are interpreted from the process working directory, not the
directory containing the TOML file. Use absolute paths when the run
may start from another directory.

Configuration deliberately supports a closed matrix rather than arbitrary
callable imports:

.. list-table::
   :header-rows: 1
   :widths: 18 22 22 38

   * - Recipe
     - Variant
     - Runner
     - Configuration boundary
   * - ``co2``
     - Not used
     - ``run_co2``
     - ``additive_sigma``, ``site_sigma``, ``fixed_ou``, or ``scalar_sigma``
       likelihood; boundary conditions and offsets are available.
   * - ``co2_o2``
     - Not used
     - ``run_rhime_co2_o2_from_prepared_inputs``
     - Fixed independent error, or ``fixed_ou`` with fixed species/site
       amplitudes; one shared channel-unit label.

Configured linked inferred OU remains separate work. The direct
``run_rhime_co2_o2_cached_sigma_from_prepared_inputs`` scientific API remains
available with explicit Python arguments. This artifact-only configuration
refactor adds no linked covariance-rank selection or rank-256 preparation;
existing represented aggregation covariance is preserved unchanged.

For ``recipe = "co2"``, the ``[likelihood]`` table accepts these closed
forms. Scalar-or-site-map values use one number or an inline table such as
``{ MHD = 24.0, TAC = 12.0 }``; the component-specific sign constraints are below.
Site maps validate every supplied value, including entries for dropped sites,
require retained-site coverage, then select retained labels.

.. list-table:: CO2 likelihood configuration
   :header-rows: 1
   :widths: 18 34 48

   * - ``kind``
     - Required keys
     - Optional keys and constraints
   * - ``additive_sigma``
     - None
     - ``sigma_prior``; non-negative ``fixed_model_mismatch``;
       ``no_model_error`` (default false). ``sigma_prior`` and
       ``no_model_error = true`` are mutually exclusive.
   * - ``site_sigma``
     - Exactly one of ``fixed_site_amplitudes`` or ``site_amplitude_prior``
     - Fixed amplitudes are a non-negative site map; the inferred-amplitude
       prior must have positive support.
   * - ``fixed_ou``
     - Positive scalar-or-site-map ``tau_hours`` and exactly one of
       ``fixed_site_amplitudes`` or ``site_amplitude_prior``
     - Fixed amplitudes are non-negative; the inferred-amplitude prior must
       have positive support.
   * - ``scalar_sigma``
     - ``eigenbasis_path`` and positive-support ``sigma_prior``
     - The eigenbasis must match the prepared artifact as described in
       :ref:`the scalar-sigma recipe <co2-scalar-sigma-recipe>`.

Prior tables use ``pdf`` plus the parameters for that family: ``normal`` uses
``mu`` and positive ``sigma``; ``truncatednormal`` also requires ``lower`` and
optionally accepts ``upper``; ``halfnormal`` uses positive ``sigma``;
``halfstudentt`` uses positive ``nu`` and ``sigma``; ``gamma`` uses positive
``alpha`` and ``beta``; ``exponential`` uses positive ``lam``; and ``uniform``
uses ordered ``lower`` and ``upper``. ``lognormal`` accepts exactly one of
``mu``/``sigma`` or positive ``mean``/``stdev``, plus optional boolean
``reparameterise``. Positive-support prior positions accept only HalfNormal,
HalfStudentT, Gamma, Exponential, Uniform with a non-negative lower bound, or
LogNormal.

Optional model components belong in their own tables. ``[model.boundary]``
accepts boolean ``enabled`` (default true), ``type``, ``frequency`` and
``anchor_time``. ``type`` selects the boundary family and each family's own
options; options of another family are rejected rather than used to infer it:

``"multiplicative"`` (default)
    Scales absolute or centered boundary sensitivity, with an optional
    ``prior`` for the scaling states.
``"additive"``
    Centred additive corrections, requiring centered preparation, with a
    finite, nonnegative ``anomaly_scale``, an optional ``anomalies`` structure
    and an optional ``mean_shift_prior`` (with ``mean_by_period``); see
    :doc:`configured_co2_priors`.
``"anomaly_scaling"``
    Scales the prescribed boundary anomaly about a ``reference``, requiring
    centered preparation, with a positive dimensionless ``scale_sd`` and the
    same optional mean shift options.

A disabled boundary cannot specify a type or any other boundary option.
For raw reusable inputs, omitting ``frequency`` selects one period;
``"monthly"`` selects calendar months, and a positive fixed duration such as
``"2D"`` selects fixed-duration periods. ``anchor_time`` is accepted only with
a fixed duration, never with monthly or omitted frequency; without it,
fixed-duration periods start at the fit's earliest selected observation. (The
RHIME parameter adapter instead defaults ``bc_freq_anchor`` to the configured
start date.) Linked CO2/O2
channels share one frequency and anchor choice. See the
:ref:`raw versus expanded boundary rules <surface-centered-boundary-contract>`
for preparation reuse and period overrides.

``[model.offset]`` requires ``prior`` and optionally
accepts ``frequency``, ``per_site`` (default true), and ``drop_first`` (default
false). A global offset (``per_site = false``) cannot set a frequency or use
``drop_first = true``.

CO2 fixed OU with inferred amplitudes also accepts positive
``initial_site_amplitudes`` in ``[likelihood]``. The zero-to-one controls
``sigma_target_accept`` and ``state_target_accept`` belong in ``[sampling]``.
With fixed amplitudes only ``state_target_accept`` (or ``target_accept``)
applies. Posterior-predictive name lists may contain only ``y`` or
``concentration``. The implementation selects the matched cached sampler
automatically for both amplitude choices.

The optional ``[sampling]`` table is shared by the supported setups.
Defaults below apply when an option is omitted; linked fixed-error sampling
uses NumPyro, while configured linked fixed OU defaults to and requires PyMC.

.. list-table:: Sampling configuration
   :header-rows: 1
   :widths: 23 18 19 40

   * - Option
     - CO2 default
     - Linked default
     - Accepted value and constraint
   * - ``draws``
     - ``1000``
     - ``1000``
     - Positive integer.
   * - ``burn``
     - ``0``
     - ``0``
     - Non-negative integer strictly less than ``draws``.
   * - ``tune``
     - ``1000``
     - ``1000``
     - Non-negative integer.
   * - ``chains``
     - ``4``
     - ``4``
     - Positive integer.
   * - ``nuts_sampler``
     - Chosen from the likelihood
     - ``"numpyro"`` for fixed error; ``"pymc"`` for OU
     - Configured ``run_co2`` rejects this option. Linked configuration accepts supported
       backends, with ``"pymc"`` required for ``fixed_ou``. Set
       ``PYTENSOR_FLAGS=floatX=float64`` before starting Python to use float64
       with NumPyro or BlackJAX. PyTensor selects the JAX precision when it
       first loads the JAX backend. The trace's ``sampler_precision`` records
       ``floatX`` and the effective JAX x64 flag.
   * - ``progressbar``
     - ``false``
     - ``false``
     - Boolean.
   * - ``save_log_likelihood``
     - ``true``
     - ``true``
     - Boolean. Set to ``false`` to skip computing and saving the posterior log likelihood.
   * - ``sample_prior_predictive``
     - ``true``
     - ``true``
     - Boolean or non-negative integer number of prior-predictive samples.
   * - ``sample_posterior_predictive``
     - ``["y"]``
     - ``["y"]``
     - Boolean or list of non-empty variable names. For inferred fixed OU,
       listed names are restricted to ``"y"`` and ``"concentration"``.
   * - ``target_accept``
     - ``0.8`` for ordinary NUTS
     - ``0.95``
     - Number strictly between zero and one. Inferred fixed-OU amplitudes use
       the separate controls below instead. With fixed OU amplitudes it tunes
       the cached state step (linked default 0.95).
   * - ``sigma_target_accept``
     - ``0.8``
     - Not available
     - CO2 inferred fixed-OU only; number strictly between zero and one.
   * - ``state_target_accept``
     - ``0.9`` (inferred); ``target_accept`` or ``0.8`` (fixed)
     - Not available
     - CO2 fixed-OU only; used when flux, boundary or offset states exist.
       Fixed amplitudes accept this or ``target_accept``, not both.
   * - ``random_seed``
     - Not set
     - Not set
     - Non-negative integer, applied to both posterior and
       posterior-predictive sampling.

For ``recipe = "co2_o2"``, ``[channels]`` must contain exactly the two tables
``[channels.co2]`` and ``[channels.o2]``. Each table requires a non-empty
``units`` string convertible to ``mol/mol``. To configure fixed errors, supply
a finite, positive ``independent_error_sd`` number for both channels::

   [channels.co2]
   units = "ppm"
   independent_error_sd = 1.0

   [channels.o2]
   units = "ppm"
   independent_error_sd = 2.0

Each ``independent_error_sd`` is numerically expressed in its sibling
``units`` scale: in this example the CO2 and O2 standard deviations are 1 ppm
and 2 ppm, respectively. The resolver does not convert these values. During
binding it expands each scalar over that channel's observation rows. The two
``units`` strings must currently be identical, although the two error values
may differ. Omit both ``independent_error_sd`` entries to use the prepared
artifact's saved error vector. Omitting only one entry is an error; omitting
both requires prepared errors when binding. Explicit configured errors must
match any saved vector, including its values and row-unit labels.

Boundary and offset options use the same equations and option names as the
CO2 recipe, nested beneath each channel. For example::

   [channels.co2.boundary]
   enabled = true
   prior = {pdf = "normal", mu = 1.0, sigma = 0.1}

   [channels.co2.boundary.activity]
   active = false
   fixed_value = 1.0

   [channels.o2.offset]
   per_site = false
   prior = {pdf = "normal", mu = 0.0, sigma = 1.0}

Supply boundary sensitivities to ``prepare_co2_o2_inputs`` as
``boundary_sensitivity={"co2": H_bc_co2, "o2": H_bc_o2}``. Each array uses its
channel's native observation axis followed by one labelled boundary-state
axis. The configured runner includes every prepared boundary by default with
the default scaling prior; ``[channels.<name>.boundary]`` overrides or disables
a channel. Direct calls pass ``boundary`` (choices), ``offset_prior`` and
``offset_args`` as mappings keyed by ``"co2"`` and ``"o2"``. For example,
``offset_prior={"o2": {"pdf": "normal", "mu": 0.0, "sigma": 1.0}}`` and
``offset_args={"o2": {"per_site": False}}`` reproduce the offset above.
Missing sensitivities, unconsumed options, unknown channels, and mixed units
with baseline terms fail before sampling.

Posterior ``co2_mu_bc`` and ``o2_mu_bc`` are boundary concentrations;
``co2_offset`` and ``o2_offset`` are offset concentrations. Each is recorded on
the joint observation axis with zero contribution to the opposite channel.
``co2_bc`` and ``o2_bc`` retain independent labelled scaling states and activity.
The optional ``baseline_concentration`` reporting sum contains only boundary
and offset terms. The coherent affine intercept ``fixed_prior_contribution``
and all flux contributions remain distinct. Thus ``modelled_concentration``
equals ``co2_o2_flux_contribution + fixed_prior_contribution`` plus the
baseline sum when present. Aggregation covariance and independent observation
error still enter the single joint likelihood once.

Standalone O2, arbitrary Python callables, and additional recipe or variant
names are rejected. Linked likelihood selection supports the fixed-error
default and ``fixed_ou``; it rejects ``additive_sigma``, ``site_sigma``,
``scalar_sigma``, inferred OU amplitudes, and unequal CO2 and O2 mole-fraction unit labels.
CO2 ppm with per-meg ``delta(O2/N2)`` O2 is configured with ``channels.o2.observable =
"delta_o2_n2"`` when the prepared artifact declares that observable (see
:doc:`co2_model_family`). Use the
direct Python interfaces for experimental combinations outside this matrix.
The linked :class:`~openghg_inversions.rhime.co2.Co2O2PreparedInputs` artifact
supports NetCDF and Zarr save/load at the prepared-input Python boundary.
Construct it through the documented preparation boundary or restore it before
binding the configured runner arguments; see :ref:`linked-prepared-replay`.
The installed linked phases consume the same artifact; see
:ref:`linked-staged-commands`.

The concrete linked configuration follows a prepare, bind, and run
sequence. The scientific array names below are the labelled inputs documented by
:func:`~openghg_inversions.rhime.co2.prepare_co2_o2_inputs`; replace them with
the products from one coherent reduction. Exactly one of
``o2_co2_flux_ratio`` and ``o2_co2_flux_ratio_unavailable_reason`` must be
non-null::

   from openghg_inversions.rhime.co2 import (
       prepare_co2_o2_inputs,
       Co2O2ModelConfig,
       run_rhime_co2_o2_from_prepared_inputs,
   )

   config = {"format_version": 1, "recipe": "co2_o2",
             "channels": {"co2": {"units": "ppm", "independent_error_sd": 1.0},
                          "o2": {"units": "ppm", "independent_error_sd": 1.0}}}
   model = Co2O2ModelConfig.from_params(config)

   prepared = prepare_co2_o2_inputs(
       co2_observations=co2_observations,
       o2_observations=o2_observations,
       co2_prior_forward_mean=co2_prior_forward_mean,
       o2_prior_forward_mean=o2_prior_forward_mean,
       co2_sensitivity=co2_sensitivity,
       o2_sensitivity=o2_sensitivity,
       o2_co2_flux_ratio=o2_co2_flux_ratio,
       o2_co2_flux_ratio_unavailable_reason=None,
       co2_aggregation_covariance=co2_aggregation_covariance,
       co2_o2_aggregation_covariance=co2_o2_aggregation_covariance,
       o2_aggregation_covariance=o2_aggregation_covariance,
       retained_prior=retained_prior,
       boundary_sensitivity={"co2": H_bc_co2},
       co2_units=model.co2_units,
       o2_units=model.o2_units,
   )
   idata = run_rhime_co2_o2_from_prepared_inputs(
       prepared_inputs=prepared, **model.bind(prepared),
   )

Unknown or unused keys in active sections are errors, reported by their dotted
path. Resolution
also rejects incompatible component choices before an artifact is loaded or a
model is built. This section defines the local CO2-family configuration
surface, not the cross-family configuration and CLI catalogue. That reference
work is tracked in `OPE-159
<https://linear.app/openghg-inversions/issue/OPE-159>`_.

Construct the CO2-specific artifact by pairing canonical RHIME inputs with all
linked products from one
:class:`~openghg_inversions.coherent_reduction.CoherentGaussianReduction`.
The :doc:`canonical RHIME workflow <rhime>` produces the durable base inputs,
and :doc:`coherent_reduction` shows how to construct ``reduction`` from the
native covariance products.
Pass ``aggregation_error_rank=None`` to keep the reduction's exact dense
unresolved covariance::

   from openghg_inversions.inversion_data import PreparedInputs
   from openghg_inversions.models.boundary import MultiplicativeChoice
   from openghg_inversions.rhime.co2 import prepare_co2_inputs
   from openghg_inversions.rhime.co2.co2_runner import (
       annotate_co2_trace, materialize_co2_inputs, build_co2_from_materialized,
   )
   from openghg_inversions.rhime.sampling import RhimeSampler, sample_rhime_model

   canonical_inputs = PreparedInputs.load("base-prepared-inputs.zarr")
   prepared = prepare_co2_inputs(
       canonical_inputs,
       reduction,
       aggregation_error_rank=None,
   )
   prepared.save("co2-coherent-dense.zarr")

   model = dict(
       offset_prior={"pdf": "normal", "mu": 0.0, "sigma": 0.1},
       offset_args={"per_site": False},
   )
   choice = MultiplicativeChoice({"pdf": "truncatednormal", "mu": 1.0, "sigma": 0.05, "lower": 0.0})
   inputs, priors, boundary = materialize_co2_inputs(prepared_inputs=prepared, boundary=choice, **model)
   built = build_co2_from_materialized(inputs, boundary=boundary, prepared_inputs=prepared, priors=priors, **model)
   idata = sample_rhime_model(built, RhimeSampler())
   annotate_co2_trace(idata, built, concentration_units=prepared.inv_inputs["mf"].attrs["units"])

Reload a durable artifact with
:meth:`openghg_inversions.rhime.co2.Co2PreparedInputs.load`. The loaded
artifact retains the selected representation, so construction does not require or
accept ``aggregation_error_mode``.

The ordinary scientific construction operations also accept one
``likelihood_builder`` with explicit ``likelihood_kwargs``. This selects
package components such as
:func:`openghg_inversions.models.fixed_ou.add_fixed_ou_gaussian_likelihood` and
:func:`openghg_inversions.models.add_site_sigma_gaussian_likelihood` after
``modelled_concentration`` has been completed. Selecting one replaces the
default additive-sigma likelihood; its scientific options belong in
``likelihood_kwargs`` rather than the default ``sigma_*`` or
``fixed_model_mismatch`` arguments. The returned trace records the selected
callable identity and its explicit options using the ordinary likelihood
provenance attributes.

.. _co2-configured-preparation:

Build a CO2 preparation from configured acquisition
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To build a preparation, replace ``data.path`` with the shared data choices
and the ``[data.acquisition]`` and ``[data.preparation]`` tables below.
Both the full runner and staged ``prepare`` first acquire continuous-surface
CO₂ through explicit surface transport (see :doc:`surface_preparation`).
Scientific preparation then filters the merged observations, derives missing
errors, builds the flux and boundary bases, and coherently reduces the native
Gaussian prior. ``run_co2`` uses the prepared inputs and affine companion in
memory. Staged ``prepare`` saves the pair for later phases.

.. code-block:: toml

   [data]
   start_date = "2020-01-01"
   end_date = "2020-02-01"
   domain = "EUROPE"
   flux_sources = ["biosphere", "fossil"]

   [data.acquisition]
   sites = ["MHD", "TAC"]
   averaging_period = "1h"
   inlet = ["10m", "185m"]
   time_resolved = true    # required by time_resolved surface transport
   surface_transport = { biosphere = "time_resolved", fossil = "integrated" }
   boundary_reference = 400.0
   boundary_reference_units = "ppm"
   boundary_mass_tolerance = 1e-4

   [data.preparation]
   # The boundary choice selects the representation when omitted.
   # boundary_representation = "centered"
   aggregation_error_rank = 512        # or "exact"
   filters = ["daytime9to5"]

   [data.preparation.basis]
   algorithm = "weighted"
   nbasis = 100

   [data.preparation.bc_basis]
   algorithm = "NESW"

   [data.preparation.native_prior]
   stdev = 0.5
   correlation_length = 1.5

   [model.boundary]
   type = "multiplicative"

The multiplicative boundary adds the transported background to the model of
absolute CO₂ observations.

``acquisition`` takes the site selectors of
:class:`~openghg_inversions.inversion_data.SiteOptions` (``time_resolved = true``
is required when any source uses ``time_resolved`` transport), one surface
transport mode per configured flux source, and store and dataset selectors (``obs_store``,
``footprint_store``, ``flux_store``, ``bc_store``, ``fp_model`` and so on) and,
with boundaries, the reference and mass tolerance. ``boundary_reference`` is a
value you choose, such as a typical background. ``bc_reference`` stores that
physical reference converted to the observation concentration units (see
:doc:`surface_preparation`). These options are checked when the configuration
is read, before any retrieval. All sources share one dimensionless native
scaling field. Generated bases use the mean magnitude of the total response
across retained observations.
The requested window and domain also belong to ``[data]``.

Under ``[data.preparation]``, ``filters`` selects observations and
``averaging_error`` controls whether variability contributes to derived
observation errors. Set ``use_bc = false`` for a preparation without boundary
inputs. ``basis`` takes ``algorithm`` (``"weighted"`` or ``"quadtree"``), ``nbasis``,
``path``, ``partition_path``, ``landsea_path``, ``outer_regions_path``,
``fix_outer_regions``. The separate ``bc_basis`` table accepts ``paths`` for
exact boundary basis files, or ``algorithm`` and ``split_height`` for the
built-in bases. Exact files take precedence.
``"region_constrained"`` is not available here yet because it needs a
configured class map (`#454
<https://github.com/openghg/openghg_inversions/issues/454>`_). ``native_prior`` gives
the constant native mean (default 1), the dimensionless marginal standard
deviation ``stdev``, and correlation lengths in degrees for the separable
exponential covariance.

Specify at most one flux basis file selector per request. An override of ``basis.path``
or ``basis.partition_path`` replaces the inherited file selection and keeps
independent basis settings. JSON and Python overrides can clear an inherited
selector with ``null`` or ``None``, respectively.

Per-source native priors
""""""""""""""""""""""""

A ``sources`` table in ``native_prior`` replaces the single shared field with
one dimensionless scaling field per flux source, each with its own mean,
amplitude and kernel. Sources are independent, and they are reduced jointly
so that the retained state is (source, region):

.. code-block:: toml

   [data.preparation.native_prior]
   restriction = "absolute_flux_weighted_mean"   # or "bucket" (default)
   class_labels_path = "native-classes.nc"       # optional class_labels on (source, lat, lon)
   retained_regions_path = "retained.json"       # optional; absolute_flux_weighted_mean only

   [data.preparation.native_prior.calibration]   # amplitudes for sources without sigma
   targets_path = "country-sd-targets.nc"
   statistic = "geometric-mean"                 # required: "minimax", "geometric-mean" or "median"
   cancellation_floor = 0.0                     # required, 0 to 1; 0 uses the plain |sum q|

   [data.preparation.native_prior.sources.co2_BASE_GPP]
   latitude_correlation_length = 3.0
   longitude_correlation_length = 6.0
   marginal = "weibull"                          # optional; lognormal when unset

   [data.preparation.native_prior.sources.co2_BASE_TER]
   latitude_correlation_length = 3.0
   longitude_correlation_length = 6.0
   marginal = "weibull"

   [data.preparation.native_prior.sources.co2_BASE_FF]
   sigma = 0.8
   correlation_length = 3.0
   geodesic_correlation_length_km = { 1 = 200.0 }

The sources must match the configured ``data.flux_sources`` (here
``["co2_BASE_GPP", "co2_BASE_TER", "co2_BASE_FF"]``). A basis partition
with a ``source`` dimension gives each source its own regions; a shared
partition or generated basis is repeated per source (``basis.path`` is not
supported). Basis generation fits one partition to the sum of each source's
mean response magnitude over retained observations.
Each source accepts ``mean``, ``sigma``, ``correlation_length``,
``latitude_correlation_length``, ``longitude_correlation_length`` (degrees) and
``geodesic_correlation_length_km``: a number makes every class a dense
great-circle kernel, a table ``{class = km}`` only those classes (a dense class
of ``n`` cells holds ``8 n**2`` bytes, so name classes of up to about 10\ :sup:`4`
cells). Classes come from ``class_labels_path`` and are uncorrelated.

``marginal`` chooses the retained-state distribution for each source:
``"lognormal"`` (the default), ``"normal"``, ``"weibull"`` or ``"gamma"``.
The native reduction supplies the target arithmetic means and covariance.
The sampled Gaussian copula preserves the marginal means and variances and
matches covariances involving Weibull or gamma marginals approximately.
Preparation records configured choices in ``alpha_prior_marginal``.
Under numpyro, gamma uses TensorFlow Probability.

Set ``data.preparation.native_prior.latent_correlation_floor`` to opt in to
eigenvalue clipping when the latent correlation matrix needs repair. The
default rejects a non-positive-definite latent correlation. Repair is
accepted only when its largest change to an implied state correlation is at
most 0.01. See :ref:`sampled-marginals` for the matching and repair details.

Sources without ``sigma`` are calibrated with
:func:`~openghg_inversions.native_b_calibration.calibrate_native_b_amplitudes`
against their own unit-amplitude kernel (separable or geodesic, with their class
labels) and the window-mean prior flux, so the calibrated amplitude is the
``sigma`` of the covariance the preparation uses; the targets file holds
``functional_weights`` on ``(functional, lat, lon)``, or on ``(source,
functional, lat, lon)`` for per-source weights, and ``target_sd`` or
``target_relative_sd`` on ``(source, functional)``. ``statistic`` and
``cancellation_floor`` have no defaults (see :doc:`native_covariance`). The
geometric mean over country totals reproduces the A1-style gross anchor.
Calibration fits one amplitude per source for each preparation window, from
that window's mean prior flux, so monthly runs refit ``sigma`` every month even
with the same targets file. A source fit is reported ``met`` only when every
targeted country is within tolerance. The provenance records the worst and the
RMS log residual, and for each country its status, target SD, achieved SD and
their ratio (``null`` where undefined, such as a country without a target).

``restriction = "bucket"`` keeps the basis buckets as the conditional-mean lift
and the bucket affine companion. ``"absolute_flux_weighted_mean"`` uses
regional means weighted by ``|window-mean flux| * cell area`` and saves the
covariance-natural lift ``U_* = B Pi.T C_alpha^-1`` from the reduction as the affine companion; it
alone accepts ``retained_regions_path`` (a JSON mapping from source to
partition labels), and other regions are marginalized into the aggregation
error. For both restriction and calibration, the window mean weights each
inventory slice by its overlap duration with the inversion window. Each
source uses the cadence declared on its flux variable or dataset when
available. If no cadence is declared or inferable, each timestamp marks a
change in flux and the final value holds through the window end. Every retained
region needs nonzero window-mean prior flux of its own source. A shared or
generated partition repeated per source usually has regions
without it (biosphere over sea, ocean over land), which preparation reports by
source and label. Leave them out with ``retained_regions_path`` or use a
source-specific partition. ``basis.fix_outer_regions`` with a generated basis is
not available with per-source priors; pass the saved partition instead. The prepared provenance records every source's mean, amplitude (and
whether it was calibrated), kernel and the calibration diagnostics.

.. _co2-temporal-aggregation:

Temporal aggregation error
""""""""""""""""""""""""""

Set ``temporal_aggregation_stdev`` under ``[data.preparation]`` to include
fixed hourly flux uncertainty around the monthly scaling field. The value
is a fractional standard deviation relative to each cell and source's
monthly RMS hourly reference flux. The hourly innovations use the spatial
kernel shape from ``native_prior``: the shared prior's correlation lengths,
or with ``native_prior.sources`` each source's own kernel, separable or
class-mixed geodesic with its class labels, rescaled to
``temporal_aggregation_stdev``. Geodesic sources reuse the dense class
blocks already built for the prior. The innovations are independent across
hours and sources before subtracting the cell's mean innovation in each
emission calendar month. This preserves monthly flux mass per cell and
source, including across country masks. The mean forward calculation still
uses the resolved hourly reference flux.

The calculation uses up to the first 24 resolved footprint ages. It requires
hourly ages starting at zero, observation bins coinciding with native
releases on UTC hour boundaries, and complete hourly flux inventories for
all contributing source months. Fresh acquisition retrieves extra flux
support for the temporal term when needed. Basis fitting and native flux
reporting use the ordinary support window. For supplied site inputs, use
:func:`~openghg_inversions.inversion_data.prepare_surface_site` with
``retain_temporal_footprints=True`` and provide the same complete inventories.
Older integrated footprint sensitivity enters the monthly forward calculation.
Sources with integrated-only transport have no hourly contribution.

The fixed temporal covariance is added to the spatial aggregation covariance
during preparation. The saved pair and likelihood use the combined covariance
with the configured exact or low-rank representation. Configured preparation
reports country totals conditional on the retained flux state. Custom preparations
that also provide country functionals use the combined covariance for complete
country conditioning. Omit the setting to
prepare spatial aggregation error alone.

Boundary representation
"""""""""""""""""""""""

Configured CO₂ acquisition requests centered boundary operands when
boundaries are enabled. One merged dataset can then feed either prepared
representation. The configured ``[model.boundary]`` choice
decides which one preparation produces: each choice class states which
representations it can bind and which extra inputs it needs
(:func:`~openghg_inversions.models.boundary.boundary_preparation`).

.. list-table:: Prepared boundary representation
   :header-rows: 1

   * - ``[model.boundary] type``
     - Omitted ``boundary_representation``
     - Explicit choice
   * - ``"multiplicative"`` (or no boundary)
     - ``"ordinary"``
     - ``"ordinary"`` or ``"centered"``
   * - ``"additive"``
     - ``"centered"``, with ``bc_centering_weights_path`` for weighted anomalies with a positive scale
     - ``"centered"`` only
   * - ``"anomaly_scaling"``
     - ``"centered"``
     - ``"centered"`` only

Use ``"centered"`` with a multiplicative boundary where precision matters,
for example for large absolute backgrounds. A saved preparation can serve
several model configurations: prepare it as ``"centered"`` to keep every
boundary family available.

Every stage checks the preparation against the configured choice. Building a
centered preparation from merged data without centered operands (the
ModelScenario route) fails; importing or sampling a preparation whose
representation the choice cannot bind fails before model construction, as does
an explicit ``boundary_representation`` that differs from a saved artifact, or
a weighted additive choice without stored weights.

Python callers can supply in-memory merged data instead of acquiring:
``run_co2(config_file=..., merged_data=merged)`` or
``handoffs.prepare(**Co2PreparationConfig.from_params(params).preparation_arguments(),
merged_data=merged, output_dir=...)``. Supplied data must match the requested
species, domain, window and exact set of flux sources. Omit
``[data.acquisition]`` when supplying ``MergedData``. Linked CO₂/O₂
configurations still import a saved artifact.

.. _co2-scalar-sigma-recipe:

Run the global scalar-sigma CO2 likelihood
------------------------------------------

Use the scalar-sigma likelihood when one global positive mismatch amplitude
must augment a fixed, possibly non-diagonal aggregation covariance. It
evaluates the exact Gaussian covariance

.. math::

   R(\sigma_{global}) = A + D_{obs} + \sigma_{global}^2 I

from one reusable eigendecomposition of ``A + D_obs``. This differs from the
default CO2 likelihood, which infers site-aligned additive amplitudes in a
diagonal covariance. It also differs from the
:ref:`fixed-OU cached-sigma recipe <co2-cached-sigma-recipe>`, which infers
site amplitudes for a time-correlated OU covariance and owns a matched sampler
with an accepted-state runtime cache. The scalar-sigma cache is instead an
external numerical preparation artifact used through the ordinary
scientific construction seam.

Prepare and save that artifact once from the same prepared CO2 inputs that
sampling will use::

   from openghg_inversions.models import save_scalar_sigma_eigenbasis
   from openghg_inversions.rhime.co2 import (
       Co2PreparedInputs,
       prepare_co2_scalar_sigma_eigenbasis,
   )

   prepared = Co2PreparedInputs.load("co2-coherent-dense.zarr")
   eigenbasis = prepare_co2_scalar_sigma_eigenbasis(prepared)
   save_scalar_sigma_eigenbasis("scalar-sigma-eigenbasis.nc", eigenbasis)

Select the package likelihood through the scientific operations::

   from openghg_inversions.models import add_scalar_sigma_eigen_likelihood
   from openghg_inversions.rhime.co2.co2_runner import (
       annotate_co2_trace, materialize_co2_inputs, build_co2_from_materialized,
   )
   from openghg_inversions.rhime.sampling import RhimeSampler, sample_rhime_model

   model = dict(
       likelihood_builder=add_scalar_sigma_eigen_likelihood,
       likelihood_kwargs={
           "eigenbasis_path": "scalar-sigma-eigenbasis.nc",
           "sigma_prior": {"pdf": "halfnormal", "sigma": 0.75},
       },
   )
   inputs, priors, boundary = materialize_co2_inputs(prepared_inputs=prepared, **model)
   built = build_co2_from_materialized(inputs, boundary=boundary, prepared_inputs=prepared, priors=priors, **model)
   trace = sample_rhime_model(built, RhimeSampler())
   annotate_co2_trace(
       trace, built, concentration_units=prepared.inv_inputs["mf"].attrs["units"],
       likelihood_builder=model["likelihood_builder"], likelihood_kwargs=model["likelihood_kwargs"],
   )

The cache stores labelled eigenvectors and eigenvalues, the aggregation-error
mode, and a fingerprint of the resolved ``A + D_obs``. Loading checks its
schema, dimensions, labels, cache/observation/reported-error unit labels, mode,
and current covariance identity before model construction. Regenerate the
cache after changing ``mf_error`` values, aggregation-error values, or the
artifact's aggregation-error representation. Changing the observation order
or the unit label also makes the cache incompatible. Loading reconstructs the
current base covariance once, but does not repeat the eigendecomposition or
add work to likelihood evaluations.

Unit conversion is caller-owned. CO2 preparation validates compatible units
at the same numeric scale but does not convert values. After numerical
conversion, ``mf``, ``mf_error``, ``sigma_global``
and, when present, ``low_rank_factor`` use one concentration unit. When
present, ``aggregation_error_covariance`` and
``diagonal_residual_variance`` use that unit squared. Configure
``sigma_prior`` for the concentration unit; in the HalfNormal example,
``sigma=0.75`` is in that unit. The cache, ``mf.units``, and
``mf_error.units`` must carry the same non-empty unit label. A consistent but
incorrectly scaled aggregation covariance will otherwise be accepted and
fingerprinted.

This is a same-unit CO2-only likelihood; it does not support the linked
mixed-unit CO2/O2 vector. A direct
:func:`openghg_inversions.rhime.co2.build_co2_model` caller may load the cache
with :func:`openghg_inversions.models.load_scalar_sigma_eigenbasis` and pass
the resulting ``eigenbasis`` in ``likelihood_kwargs``. See the
:doc:`scalar-sigma API reference
<../reference/openghg_inversions.models.scalar_sigma>` for signatures and
object contracts.

.. _linked-co2-o2-model:

CO2/O2 shared-state model
-------------------------

The CO2/O2 recipe applies one retained state to both observation channels.
Its public boundaries are
:func:`openghg_inversions.rhime.co2.prepare_co2_o2_inputs` for labelled
preparation, :func:`openghg_inversions.rhime.co2.build_co2_o2_model` for graph
construction, and
:func:`openghg_inversions.rhime.co2.run_rhime_co2_o2_from_prepared_inputs` for
materialization, sampling, and trace metadata.

The default joint recipe uses fixed, row-labelled independent error. The
same-unit fixed-OU option below adds independent species/site mismatch blocks
while preserving the prepared cross-channel aggregation covariance.

Partition that state as

.. math::

   \alpha =
   \begin{bmatrix}
      \alpha_{shared} \\
      \alpha_{CO_2,ocean} \\
      \alpha_{O_2,ocean}
   \end{bmatrix},

where :math:`\alpha_{shared}` contains the gross primary production (GPP),
terrestrial ecosystem respiration (TER), and fossil-fuel states.
The joint coherent flux contribution is

.. math::

   H_{joint} =
   \begin{bmatrix}
      H_{CO_2,shared} & H_{CO_2,ocean} & 0 \\
      H_{O_2,shared}^{eff} & 0 & H_{O_2,ocean}
   \end{bmatrix},
   \qquad
   b_{joint} =
   \begin{bmatrix} b_{CO_2} \\ b_{O_2} \end{bmatrix},
   \qquad
   \mu_{flux} = b_{joint} + H_{joint}\alpha.

Equivalently, coherent reduction may be written in centred or affine form,

.. math::

   \mu_{flux}
   = \mu_{prior} + H_{joint}(\alpha - m_\alpha)
   = (\mu_{prior} - H_{joint}m_\alpha) + H_{joint}\alpha.

The prepared ``fixed_prior_contribution`` is the parenthesized affine
intercept, not the complete prior-forward concentration. Each channel may
add an independent boundary scaling state :math:`\beta_c` through its native
boundary sensitivity :math:`H_{bc,c}`, and an observation-aligned offset
:math:`o_c`. The complete likelihood mean is

.. math::

   \mu_{joint} = \mu_{flux}
   + \begin{bmatrix} H_{bc,CO_2}\beta_{CO_2} \\ H_{bc,O_2}\beta_{O_2} \end{bmatrix}
   + \begin{bmatrix} o_{CO_2} \\ o_{O_2} \end{bmatrix}.

An omitted channel term is zero. These boundary and offset contributions form
the optional reporting baseline; they remain distinct from the coherent affine
intercept and shared or tracer-specific flux states. Boundary terms currently
require identical channel units; each channel's offset is in that channel's
own units.

Thus this is a row-stacked, block-sparse sensitivity acting on one state vector,
not two independent block-diagonal models. Its fixed-error likelihood is

.. math::

   \begin{bmatrix} y_{CO_2} \\ y_{O_2} \end{bmatrix}
   \mid \alpha, \beta_{CO_2}, \beta_{O_2}, o_{CO_2}, o_{O_2}
   \sim \mathcal N\!\left(
      \mu_{joint},
      \begin{bmatrix}
         A_{CO_2,CO_2} & A_{CO_2,O_2} \\
         A_{O_2,CO_2} & A_{O_2,O_2}
      \end{bmatrix}
      + \operatorname{diag}(s_{independent}^2)
   \right).

These quantities must come from one coherent reduction. With native state
mean :math:`m`, covariance :math:`B`, joint native observation sensitivity
:math:`G`, and retained-state restriction :math:`\Pi`,

.. math::

   C_\alpha &= \Pi B\Pi^\mathsf{T}, \\
   H_{joint} &= GB\Pi^\mathsf{T}C_\alpha^{-1}, \\
   b_{joint} &= Gm - H_{joint}\Pi m, \\
   A &= GBG^\mathsf{T} - H_{joint}C_\alpha H_{joint}^\mathsf{T}.

These reduction identities are exact for a jointly Gaussian native state. As
in the CO₂-only recipe, using the projected arithmetic moments for a correlated
LogNormal positive retained state is a moment-matched approximation, not exact
LogNormal marginalization. Positivity and the scientific suitability of that
approximation must be justified independently.

In particular, the off-diagonal :math:`A_{CO_2,O_2}` block is part of the
coherent-reduction contract. See the :doc:`full derivation
<coherent_reduction>` for its assumptions and limitations.

Preparation accepts separate native channel arrays, then gathers their rows on
one ``(species, channel_observation)`` observation index before the model
applies the joint sensitivity once. Before calling
:func:`~openghg_inversions.rhime.co2.prepare_co2_o2_inputs`, callers must
numerically convert observations, prior-forward means, sensitivities, and every
covariance block into mutually consistent channel units. The ``co2_units`` and
``o2_units`` arguments only attach labels; they do not convert or validate
numerical scales, so incorrectly scaled values can pass preparation. Before
calling
:func:`~openghg_inversions.rhime.co2.run_rhime_co2_o2_from_prepared_inputs`,
callers must convert ``independent_error_sd`` into the corresponding
observation-row units and attach matching ``observation_units`` labels. Supply
it at preparation to preserve that policy for replay, or pass it explicitly to
the runner when the prepared artifact has no error vector. Each row then
retains its declared native units and numerical scale.
Verification-game inputs may use ppm for both channels, while real atmospheric
O2 observations may use per-meg delta(O2/N2).
The prepared channel fields are named ``co2_sensitivity`` and
``o2_sensitivity``; their gathered model-data variable is
``co2_o2_sensitivity``.
``independent_error_sd`` and every covariance row and column must use the
corresponding observation-row units. Any future numerical scaling or whitening
must be a named transformation applied consistently to observations, model
mean, independent error, and all joint covariance blocks, while retaining
physical-unit outputs and provenance. The displayed row stack is the
mathematical model: every sensitivity and covariance block must still be produced
by the same reduction.

The graph names the gathered linear signal ``co2_o2_flux_contribution`` and the
complete affine sum and likelihood mean ``modelled_concentration``. In
model-variable vocabulary,

.. math::

   \mathtt{modelled\_concentration}
   = \mathtt{fixed\_prior\_contribution}
   + \mathtt{co2\_o2\_flux\_contribution}.

Persist sampled CO2/O2 results with
:func:`openghg_inversions.serialization.save_trace` and restore them
with :func:`openghg_inversions.serialization.load_trace`; this is the
declared boundary for preserving gathered MultiIndex coordinates.

.. _linked-prepared-replay:

Save and replay linked prepared inputs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To retain the fixed observation-error policy with the scientific inputs, pass
``independent_error_sd`` to ``prepare_co2_o2_inputs``. This optional vector must
use the gathered ``observation`` axis, including its exact index labels and
level names, and matching observation-aligned ``observation_units``. Its values
must be finite, positive standard deviations already expressed in each row's
declared units; preparation does not convert their numerical scale.
Preparation checks the error vector's index and unit-coordinate structure,
and validates any already eager values. Dask error payloads and auxiliary
unit coordinates remain lazy. Restoring an external artifact and the runners'
model-input materialization boundary check their values and row-unit agreement.

For an existing ``prepared`` object, construct the vector from its gathered
observations and attach it with ``dataclasses.replace``. This example uses
0.5 in the CO2 row units and 1.0 in the O2 row units; choose scales appropriate
to the measurements::

   from dataclasses import replace

   import xarray as xr

   observations = prepared.observations
   independent_error_sd = xr.where(
       observations["species"] == "co2", 0.5, 1.0,
   ).assign_coords(
       observation_units=observations["observation_units"],
   ).rename("independent_error_sd")
   prepared = replace(prepared, independent_error_sd=independent_error_sd)

The vector retains the joint observation index and row-unit labels. Constructing
it uses the species labels and leaves the observation payload unread.

With that vector included, save and replay the linked inputs::

   from openghg_inversions.rhime.co2 import (
       Co2O2PreparedInputs,
       run_rhime_co2_o2_from_prepared_inputs,
   )

   prepared.save("co2-o2-prepared.nc")  # .zarr is also supported
   restored = Co2O2PreparedInputs.load("co2-o2-prepared.nc")
   idata = run_rhime_co2_o2_from_prepared_inputs(prepared_inputs=restored)

Both ordinary and cached linked runners use the saved error vector when their
``independent_error_sd`` argument is omitted. If supplied explicitly alongside
a prepared vector, its labels, units and values must match; a different error
policy raises an error before sampling. When preparation omits this optional
field, replay still requires an explicit labelled vector. The TOML binding
uses saved errors when both channel error settings are omitted; otherwise it
expands the configured scalars and checks the same match.

The versioned prepared artifact preserves the joint observations and affine
intercept, separate native channel sensitivities, joint aggregation covariance
including cross-channel blocks, retained prior, signed-ratio data or its
unavailability reason, optional boundary sensitivities, and provenance.
Unequal channel lengths, MultiIndex identities and per-row units survive the
round trip. Mixed integer/string labels, such as integer ``1`` and string
``"1"``, remain distinct after NetCDF/Zarr replay. For an in-memory labelled
tree, use
:meth:`~openghg_inversions.rhime.co2.Co2O2PreparedInputs.to_datatree` and
:meth:`~openghg_inversions.rhime.co2.Co2O2PreparedInputs.from_datatree`.
The saved preparation contains scientific inputs; persist the sampled trace
separately with :func:`openghg_inversions.serialization.save_trace`.
Saving passes related arrays to the xarray writer together. Dask payloads
remain lazy until the writer evaluates their chunks, rather than assembling
complete arrays in memory first. Zarr writing lazily regularizes ragged chunks
or aligns them with explicit storage chunks; existing regular chunks are
preserved when no override is specified. Saving trusts the scientific inputs
supplied by preparation; it does not repeat their numerical validation. Loading
an external artifact returns eagerly loaded, validated inputs. Both operations
leave the caller's input arrays unchanged.

Separate linked PARIS products
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`~openghg_inversions.postprocessing.linked_paris_outputs.make_co2_o2_paris_outputs`
projects one linked posterior into separate CO2 and O2 products. It supports
``template_version="latest"``: concentration v04 and native flux v03. The
adapter operates after sampling, using the prepared inputs and restored trace;
the staged linked route also exposes these products through
``output_format="paris"`` (see :ref:`linked-staged-commands`). Direct callers can use::

   from openghg_inversions.postprocessing.linked_paris_outputs import (
       make_co2_o2_paris_outputs,
   )

   products = make_co2_o2_paris_outputs(
       idata, prepared, obs_avg_period="4h", output_path="paris",
   )
   co2_concentration = products["co2"]["concentration"]
   # Absent for a declared delta(O2/N2) O2 channel (see below).
   o2_concentration = products["o2"].get("concentration")

Observations require site labels and datetime coordinates marking interval
starts. Concentration products hold dry-air mole fractions convertible to
``mol mol-1``. A declared ``delta(O2/N2)`` O2 channel therefore has no PARIS
concentration product (``products["o2"]`` holds only a requested flux product);
its per-meg values, residuals and offsets are in the linked basic products,
labelled by the ``units``, ``observable`` and ``o2_n2_reference_ratio``
attributes. Undeclared per-meg O2, or a declaration whose units do not match the
O2 rows, raises an explicit error before any product is chosen. Prior flux-scale draws and
prior draws for selected boundary/offset terms are required; keep the sampler's
prior-predictive sampling enabled. Prior and posterior may have different
numbers of draws or chains. Fixed states use their actual prior draws rather
than replacing them with the unconstrained prior mean.

Each concentration file contains posterior predictions, observed-minus-modelled
residuals, selected source contributions, the coherent affine contribution,
and the boundary/offset contribution. Shared GPP, TER, and fossil-fuel states
are reused; each ocean term selects only its tracer's state. The v04
``mf_bc_*`` fields include boundary plus bias, while ``mf_bias_*`` reports the
bias subset. The affine term is separately named ``mf_coherent_prior`` and is
not silently classified as boundary. Thus the total closes as the sum of
source terms, affine contribution, and ``mf_bc_*``; do not add ``mf_bias_*``
again. Residual and affine variables are explicitly named extensions to the
existing template.

For draw-level diagnostics,
:func:`~openghg_inversions.postprocessing.linked_paris_outputs.reconstruct_co2_o2_concentrations`
returns channel-labelled components in their original concentration units.
Posterior chain/draw labels remain shared across both channels; prior sample
axes are named ``prior_chain`` and ``prior_draw``. Separate files contain
marginal summaries, not independently fitted posteriors. Keep the original
linked trace to retain cross-channel posterior covariance and the joint
likelihood. Both products record the template version, selected species,
scientific roles, preparation provenance, and signed-ratio provenance.

Native flux products are optional. Supply ``native_flux_bases={"co2": co2_basis,
"o2": o2_basis}`` with ``start_date``, ``end_date``, and the usual country-file
arguments. Each supported single-source total-flux ``BasisFunctions`` uses a bucket
operator and must
use exactly the full retained state labels and a prior flux convertible to
``mol m-2 s-1``. Its response to the other tracer's private states must be zero.
O2 signs and any spatial oxidation ratios must already be present in its
native prior flux. The adapter passes the same joint trace to the existing
PARIS flux/country writer; it never reconstructs native flux from a
concentration sensitivity or invents scalar oxidation ratios.

This native path reports uncertainty conditional on the retained state,
recorded in the product metadata. It does not reconstruct unresolved native
conditional covariance, overlapping source grids, or a coherent conditional
native map. Those representations require an explicit native reconstruction
contract and are outside this bounded adapter. No combined two-tracer PARIS
schema is emitted.

Signed oxidation ratios
^^^^^^^^^^^^^^^^^^^^^^^

The signed oxidation ratio is fixed in this recipe and already folded into the
shared-state O2 sensitivity. When it is representable by retained-state or
source-resolved values :math:`R`,

.. math::

   H_{O_2,shared}^{eff}
   = H_{O_2,ratio\text{-}free}\operatorname{diag}(R).

Native paired-flux construction may instead apply spatially resolved ratios
before footprint convolution, in which case no unique retained-state
:math:`R` is available. Preparation records that status and its reason rather
than inventing scalar values; the supplied effective O2 sensitivity remains the
scientific input.

Because this recipe receives the O2 sensitivity with the fixed ratio already
applied upstream, its builder applies the gathered sensitivity directly to the
unchanged shared state with ``apply_linear_sensitivity``. If a fixed or
inferred oxidation ratio were instead explicit model state, the recipe would
visibly form ``o2_state = oxidation_ratio * co2_state`` before applying the
ratio-free O2 sensitivity. The :doc:`Ramsden methane/ethane model
<../experimental/ramsden2022>` follows that explicit pattern for its emission
ratio. That future CO2/O2 coupling work is tracked in `OPE-118
<https://linear.app/openghg-inversions/issue/OPE-118>`_.

.. _co2-cached-sigma-recipe:

Fixed OU with inferred site amplitudes
--------------------------------------

``run_co2`` selects the matched cached implementation for fixed-tau OU with
independently inferred site amplitudes. It owns the PyMC graph and sampler: the
sigma-only No-U-Turn Sampler (NUTS) step runs first against
the exact conditional likelihood. The sampler then rebuilds the
state-likelihood quadratic for the site amplitudes returned by that transition,
and stock state NUTS reads that cache without refactorizing the observation
covariance during its trajectory.

The runner begins from an already assembled coherent-reduction
:class:`~openghg_inversions.rhime.co2.Co2PreparedInputs` artifact; it does not
perform coherent reduction. Its ``inv_inputs`` must contain ``H``,
``alpha_prior_mean``,
``alpha_prior_covariance``, ``fixed_prior_contribution``, ``mf``, and
``mf_error``. The observation arrays share one ``nmeasure`` row order, while
the prior arrays share ``H``'s state labels. A low-rank artifact contains
``low_rank_factor`` and ``diagonal_residual_variance``; a dense artifact
instead contains ``aggregation_error_covariance``. The artifact records which
one representation its runner must use. Optional ``state_is_active`` and
``state_fixed_value`` variables carry the prepared state-activity policy.
The observation array must also have observation-aligned ``site`` and ``time``
coordinates. Times must be finite and unique within each site, although rows
may be interleaved or unsorted. Datetime coordinates are converted to elapsed
hours; numeric time coordinates are interpreted directly as hours. If
``tau_hours`` is a mapping, it must cover every retained site label; all supplied values are validated,
including entries for dropped sites.

Boundary and offset selection uses ``[model.boundary]`` and
``[model.offset]`` as for other CO2 likelihoods. In Python, the runner
:func:`~openghg_inversions.rhime.co2.co2_cached_sigma_runner.build_rhime_co2_cached_sigma`
accepts a boundary choice as ``boundary``, ``offset_prior`` and the
``offset_args`` convenience mapping. It binds the choice, materializes it
with the selected inputs, and constructs the same graph as the numerical
builder
:func:`~openghg_inversions.rhime.co2.co2_cached_sigma_model.build_co2_cached_sigma_model`.
Direct builder callers pass the bound boundary component as ``boundary`` (see
:ref:`co2-boundary-binding`), ``offset_prior``, and separate ``offset_freq``,
``offset_drop_first`` and ``offset_per_site`` values; the builder accepts
neither a choice nor ``offset_args``, and materializes its arguments together.
The offset prior's location and scale parameters use the observations'
concentration units.
These coefficients join the flux coefficients only inside the private cached
likelihood calculation; their public scientific variables and contributions
remain separate.

Centered multiplicative boundary operands are supported by the ordinary
stock-PyMC fixed-OU likelihood and the matched cached sampler for CO₂ and linked
CO₂/O₂. See :doc:`co2_boundary_corrections` for the precision requirements.
The single-channel runner selects the
ordinary route with ``likelihood_builder=add_fixed_ou_gaussian_likelihood``. The likelihood and
amplitude update use directly composed centered means, while public BC states,
priors and concentration outputs retain their physical meaning. See the
:ref:`centered boundary contract <surface-centered-boundary-contract>` for
period alignment, fixed states, restoration and persistence limits, including the
supported built-in likelihoods.

:doc:`coherent_reduction` describes the linked retained prior, effective
operator, affine contribution, and unresolved covariance.
:func:`openghg_inversions.rhime.co2.prepare_co2_inputs` assembles those
products with canonical observations and metadata at the durable CO2 boundary.

The reduction itself is exact under its stated Gaussian assumptions. An LRPD
artifact is a separate downstream numerical approximation of its unresolved
covariance. The cached runner can retain every mode above the scale-relative
numerical tolerance and carry the remaining marginal variance in the diagonal
tail. This is exact when every positive mode exceeds that tolerance, but it
generally produces a full numerical-rank factor and is not the intended
scaling path.

By default the factor width comes from the whitened spectrum. Preparation
solves :math:`A u_i = \mu_i R_0 u_i`, where :math:`A` is the unresolved
covariance and :math:`R_0` is a reference mismatch covariance: the reported
observation error plus a reference amplitude, optionally with within-site OU
correlation. It counts the whitened eigenvalues :math:`\mu_i` above 0.1 and
uses that count as the factor width; an optional dropped-mode KL budget can
only increase it. The whitened modes are not stored: the factor is still the
leading ordinary eigenmodes of :math:`A`, with the remaining marginal variance
on the diagonal tail.

The selected rank depends strongly on :math:`R_0`: larger amplitudes whiten
more of :math:`A` away. The rank criteria live on
:class:`~openghg_inversions.observation_error.WhitenedRankRule`
(``aggregation_error_rank``); the reference is a separate
``reference_covariance`` input, which the rule requires. Choose it for the
intended likelihood. For example, evaluate the fixed-OU mismatch covariance
at the run's representative site amplitudes and OU time scales. A site
mapping must cover every site in the preparation::

   from openghg_inversions.models.fixed_ou import fixed_ou_mismatch_covariance
   from openghg_inversions.observation_error import WhitenedRankRule
   from openghg_inversions.rhime.co2 import prepare_co2_inputs

   observations = canonical_inputs.inv_inputs
   reference = fixed_ou_mismatch_covariance(
       observations["mf"],
       observations["mf_error"],
       fixed_site_amplitudes={"BSD": 2.0, "TAC": 2.5},
       amplitude_units="ppm",
       tau_hours={"BSD": 24.0, "TAC": 18.0},
   )
   prepared = prepare_co2_inputs(
       canonical_inputs,
       reduction,
       aggregation_error_rank=WhitenedRankRule(mu_threshold=0.1),
       reference_covariance=reference,
   )
   prepared.save("co2-coherent-low-rank.zarr")

Supply ``reference_covariance`` as a labelled observation-by-observation
covariance, whether evaluated as above or obtained from another mismatch
model. Its rows and columns must follow the canonical observation order, and its
units must be a squared mole-fraction unit such as ``(ppb)^2``; it is
converted to the observation units. An optional ``description`` attribute (a
JSON object or text) is recorded in provenance.
Preparation uses it as one dense matrix that must be numerically positive
definite. At about 5,300 observations this costs a few seconds and about
230 MB. ``run_co2``
and the staged ``prepare`` handoff accept the same ``aggregation_error_rank``
and ``reference_covariance`` when they create a preparation.

Provenance ``aggregation_error_rank_selection`` records the reference's name,
units, conversion factor and description (for built references, the settings
as supplied and the amplitudes converted to observation units) together with the
criteria, the count above the threshold, the chosen rank and the dropped-mode
KL :math:`\tfrac12\sum_{i>k}[\mu_i - \log(1 + \mu_i)]`. That KL describes
the whitened truncation at :math:`R_0` without the diagonal tail, not the
stored representation, which keeps the leading ordinary eigenmodes of
:math:`A` instead. ``stored_representation_kl`` is the KL of what is stored,
:math:`\mathrm{KL}(N(0, R_0 + A)\,\|\,N(0, R_0 + F F^\top + \mathrm{diag}(d)))`
at the same reference; it can be several times the spectral value, most of
all when :math:`R_0` has little white noise (see below). Computing it costs two more
dense Cholesky factorizations and a dense solve. If a total cannot be Cholesky
factorized, the KL is recorded as ``None`` with the reason under
``stored_representation_kl_unavailable`` and the low-rank approximation is
kept. Roundoff is a possible cause: LRPD accepts small negative eigenvalues of
:math:`A` that :math:`R_0` may not cover, and an :math:`R_0` far below the
scale of :math:`A` can round away when added.

Keep the likelihood's white-noise floor in :math:`R_0`. In the example above
the white part comes from the reported observation error. If that is near
zero, an OU reference is weak in high-frequency
directions: with hourly data and a 5 h time scale, adjacent hours have
correlation 0.82 and those directions get only about 10% of the site
variance. The stored diagonal tail spreads discarded variance evenly across
frequencies, so its error is magnified there, and ``stored_representation_kl``
can be an order of magnitude larger than the spectral KL. A white floor
comparable to the OU amplitudes reduces that gap to a few-fold. If the
likelihood adds a floor that ``mf_error`` does not carry, such as a minimum
error or a fixed model-error term, include it in the reference. With
``fixed_ou_mismatch_covariance``, pass as ``observation_error`` the combined
white standard deviation, for example
``np.sqrt(mf_error**2 + floor**2).assign_attrs(units=mf_error.units)``
(arithmetic drops the ``units`` attribute, which the evaluation requires).

The rule is a screening heuristic, not a bound on posterior error: the rank it
selects depends on the reference covariance and should be checked for the
intended likelihood.

A large selected rank usually means the basis is too coarse for the data: the
unresolved covariance :math:`A` is large compared with the noise, typically
near strong sources or domain borders. Increasing the rank keeps the
likelihood faithful but raises its cost roughly as :math:`O(n r^2)`; refining
the basis there reduces :math:`A` itself.

An integer rank is an explicit override for benchmarking. With a
``reference_covariance``, the spectrum is still computed and recorded, and
preparation issues a ``UserWarning`` when the integer is below the rule rank.
Without one, the integer is used as given and no rank selection is
recorded::

   prepared = prepare_co2_inputs(canonical_inputs, reduction, aggregation_error_rank=1024)

The approximation preserves the dense covariance diagonal up to accepted
roundoff and diagonal-tail clipping, recorded by
``diagonal_preservation_error``. A chosen rank is not evidence that the
approximation is adequate for an inversion. Assess the resulting total
likelihood covariance and log density for representative observation-error,
site-amplitude, and OU profiles, especially when model-mismatch error is
small. See :doc:`coherent_reduction` for the dense preparation cost and the
other retained-spectrum and reconstruction diagnostics.

For example::

   from openghg_inversions.rhime.co2 import run_co2

   result = run_co2(params={
       "recipe": "co2",
       "data": {
           "path": "co2-coherent-low-rank.zarr",
           "start_date": "2020-01-01", "end_date": "2020-02-01",
           "domain": "EUROPE",
       },
       "likelihood": {
           "kind": "fixed_ou", "tau_hours": {"BSD": 24.0, "TAC": 18.0},
           "site_amplitude_prior": {"pdf": "gamma", "alpha": 2.0, "beta": 3.0},
       },
       "model": {
           "boundary": {"enabled": True, "prior": {
               "pdf": "truncatednormal", "mu": 1.0, "sigma": 0.05, "lower": 0.0,
           }},
           "offset": {"prior": {"pdf": "normal", "mu": 0.0, "sigma": 0.1},
                      "per_site": False},
       },
       "sampling": {"draws": 1000, "tune": 1000, "chains": 4,
                    "random_seed": 20260913},
       "outputs": {"output_format": "none"},
   })
   idata = result.idata

The runner updates site amplitudes before any active state coefficients
and uses process spawning for multiple chains. Optional ``sigma_target_accept``
and ``state_target_accept`` belong in ``[sampling]``; a generic
``sampling.target_accept`` is rejected for this model. The state-likelihood
quadratic cache and fixed-OU generalized eigenbasis are runtime numerical state
derived from materialized prepared inputs, not external cache artifacts.

Fixed site amplitudes
^^^^^^^^^^^^^^^^^^^^^

``fixed_site_amplitudes`` selects the same graph and sampler with known
amplitudes. They are stored as ``ou_site_amplitude`` model data, so traces
carry them in ``constant_data`` rather than ``posterior``. The exact
state-likelihood quadratic is built once, for those values, before sampling;
there is no amplitude step and no refresh, and stock state NUTS samples
``model.logp(free_RVs) + cached quadratic``. Previously this choice used plain
PyMC NUTS, which rebuilt the whitened low-rank factor and the Woodbury Cholesky
factor on every density and gradient evaluation even though they cannot change.
``sampling.sigma_target_accept`` is rejected; ``sampling.state_target_accept``
or ``sampling.target_accept`` (not both) tunes the state step, defaulting to
0.8. At least one flux, boundary or offset state must be active. Fixed
amplitudes must be finite and non-negative and must give a positive-definite
covariance. The recorded inference algorithm is
``cached_fixed_ou_state_nuts``.

The graph exposes one exact observed ``y`` distribution. Native
``pm.sample_prior_predictive``, ``pm.sample_posterior_predictive`` and
``pm.compute_log_likelihood`` therefore use each draw's complete mean and
amplitudes without reading the sampler cache. The matched state NUTS step
uses an explicitly compiled cached quadratic with the same priors and
transform Jacobians; it does not refactor the observation covariance during
state trajectories. Prepared observations, covariance, designs and activity
masks must remain fixed; rebuild the recipe to replace them.

``log_likelihood.y`` contains one normalized scalar per ``(chain, draw)`` for
the complete observation vector. With fixed amplitudes, the runner evaluates
the same normalized quadratic used during sampling on the retained draws.
Its ``rhime_likelihood_scope`` is ``joint_observation_vector``; it is unsuitable
for pointwise LOO or WAIC. Set ``sampling.save_log_likelihood = false`` to omit
the group while still saving posterior draws and sampler diagnostics.
Both predictive groups contain complete correlated observation vectors and
carry the same joint scope and concentration units. Prediction can be disabled
independently through the sampling configuration.

The shared sampler derives separate prior and posterior prediction streams
from ``sampling.random_seed``. Toggling prior prediction does not
change posterior prediction or MCMC. For low-level ``RhimeSampler`` callers, an explicit predictive ``random_seed``
overrides the posterior stream, including ``None`` for an unseeded draw.
The matched implementation accepts posterior names ``y`` and ``concentration`` (the same
observation variable), or a boolean; an empty sequence disables prediction.
Only ``random_seed`` is supported in ``posterior_predictive_kwargs``.

The builder returns ``initial_values`` containing physical amplitude defaults
from the prior's PyMC support point and any boundary/offset prior start strategies.
Explicit ``initial_site_amplitudes`` must lie strictly inside the prior support
and have finite transformed values. Low-level ``RhimeSampler`` callers may merge
``sample_kwargs["initvals"]`` over these defaults, including transformed keys
and per-chain mappings. For direct low-level sampling, pass this mapping as
``initvals`` and construct the matched step with ``cached_state_logp`` and an
initial point resolved from those defaults. The public graph carries no custom
initial-value metadata, so generic log-likelihood computation works directly.

This route supports independent HalfNormal, HalfStudentT, Exponential, Gamma,
LogNormal and Uniform amplitude priors with non-negative support, and fixed
positive OU timescales. The conditional amplitude update derives its prior density
and transform Jacobian from the scientific graph, including the interval transform
for a bounded Uniform prior. The matched sampler uses a direct LogNormal variable
and warns when an explicit ``reparameterise = true`` request is normalized to
that construction; the physical distribution is unchanged.
Sampled tau and hierarchical amplitude priors are not supported.
The route is PyMC-only because it constructs and owns a PyMC ``CompoundStep``.
The ordinary stock-PyMC fixed-OU likelihood above remains an independent
log-density/gradient reference.
For the covariance transform, cached quadratic, numerical routing and cache
lifecycle, see :doc:`../development/fixed_ou_likelihood`.

The exponential within-site covariance follows the stationary process of
`Uhlenbeck and Ornstein (1930)
<https://doi.org/10.1103/PhysRev.36.823>`_. The named recipe and its matched
runtime state-likelihood cache are implemented and versioned by OpenGHG
Inversions.

Built-in aggregation covariance relies on the guarantees of its construction
pipeline. The runner selects and validates prepared aggregation-error arrays
through :func:`openghg_inversions.observation_error.resolve_aggregation_error`.
A custom pipeline that constructs an ``ObservationCovariance`` directly owns the
completeness, coherence, and numerical covariance guarantees of that object;
there is no separate public complete-covariance validator.


Linked fixed-OU mismatch and cached sampling
--------------------------------------------

The linked prepared-input runner accepts ``tau_hours`` together with either
``fixed_site_amplitudes`` or ``site_amplitude_prior``. It uses the same fixed-OU
numerical component as the CO2 recipe, with groups defined by both species and
site. The complete joint covariance is

.. math::

   R = A_{joint} + M + D_{obs}
       + \operatorname{blockdiag}_{(species, site)}
         \left(\sigma_{species,site}^{2} T_{species,site}\right),
   \qquad T_{ij}=\exp(-|t_i-t_j|/\tau_{species,site}).

``A_joint`` is the prepared aggregation covariance, including any cross-channel
blocks. The default is :math:`M=0`. With :doc:`outer-flux marginalisation
<atmospheric_baseline>`, :math:`M` is the joint covariance induced by the shared
outer states, including their cross-channel contribution. ``D_obs`` is the
squared reported independent error. Rows may be irregular and interleaved. The
OU groups preserve their original row positions. Different channels at the
same site have separate amplitudes and no cross-channel OU contribution.
Inferred amplitudes require the same concentration units in both channels;
fixed amplitudes may use mixed channel units as described below.

Numerically centered boundary operands support the ordinary fixed-OU likelihood
with either multiplicative scales or additive corrections. The linked model may
combine centered multiplicative CO2 boundaries with centered additive O2
corrections. Subtracting the same fixed reference contribution :math:`s` from
the observations and model mean leaves the residual unchanged:
:math:`y-\mu=(y-s)-(\mu-s)`. The covariance and the multiplicative boundary
prior are unchanged. Public boundary and total concentration outputs remain
absolute; trace annotation restores observed and predictive concentrations once.
This composition is also supported by the cached fixed-OU route.

Tau is fixed in hours. A scalar tau or fixed amplitude applies independently
to every observed group. Mappings must cover labels such as ``co2:MHD`` and
``o2:MHD``. Each amplitude is in its own channel's units. When the channels
share a unit, amplitudes and their prior scales use that unit. With mixed units,
such as CO2 in ppm and per-meg delta(O2/N2) O2, a nonzero fixed amplitude must be
a ``co2:SITE``/``o2:SITE`` mapping, and inferred amplitudes (one prior for every
group) are rejected. For mixed units, call the prepared-input Python runner
:func:`~openghg_inversions.rhime.co2.co2_o2_runner.run_rhime_co2_o2_from_prepared_inputs`.
Trace amplitudes then carry an ``ou_units`` coordinate. For channels using the
same concentration unit, the linked TOML configuration can include:

.. code-block:: toml

   recipe = "co2_o2"
   [likelihood]
   kind = "fixed_ou"
   tau_hours = { "co2:MHD" = 6.0, "o2:MHD" = 8.0 }
   fixed_site_amplitudes = { "co2:MHD" = 0.4, "o2:MHD" = 0.7 }

Fixed linked amplitudes are sampled by the cached fixed-OU sampler, whether
they come from this configuration, the saved ``sample`` phase or the direct
prepared-input runner: the joint state quadratic is built once and only the
state NUTS step runs, tuned by ``target_accept`` (default 0.95). The trace
keeps the ``co2_o2`` recipe annotations, with ``ou_site_amplitude`` (and its
``ou_units``) in ``constant_data``, and records the algorithm
``cached_fixed_ou_state_nuts``. :func:`~openghg_inversions.rhime.co2.co2_o2_runner.build_rhime_co2_o2`
still builds the plain graph for prior prediction.

In direct Python calls to the linked prepared-input runner, replace the
``fixed_site_amplitudes`` argument with ``site_amplitude_prior`` to infer
amplitudes with stock PyMC. The optimized runner
:func:`openghg_inversions.rhime.co2.run_rhime_co2_o2_cached_sigma_from_prepared_inputs`
uses independent positive amplitude priors and the existing CO2
sigma-then-state ``CompoundStep``. It refreshes the exact state quadratic only
when returned amplitude values change, then updates all active flux, boundary,
and offset coefficients against that cache. It also accepts
``fixed_site_amplitudes`` (then without the amplitude step and without
``sigma_target_accept``). Its builder is
:func:`openghg_inversions.rhime.co2.build_co2_o2_cached_sigma_model`.

For inferred linked amplitudes, use the direct Python scientific APIs with
explicit ``site_amplitude_prior``, ``tau_hours`` and optional
``initial_site_amplitudes`` arguments. The cached runner also accepts separate
``sigma_target_accept`` and ``state_target_accept`` controls. Both direct OU
routes require ``nuts_sampler="pymc"``. Concrete linked configuration and
installed saved phases currently accept fixed amplitudes only.

Both routes retain species and native channel identity in the trace. The
``ou_site`` coordinate uses the species/site labels, with ``ou_species`` and
``ou_station`` coordinates describing each group. Amplitudes retain
concentration units and ``ou_tau_hours`` retains hours through serialization.
The cached runner uses the same native prediction and cached state sampling
interface as the CO2 runner described above. It supplies one normalized joint
log likelihood per posterior draw and optional correlated joint prior and
posterior predictive vectors, preserving cross-channel aggregation covariance.
The joint likelihood must not be treated as pointwise observation densities.

Linked runners using PyMC's default trace recorder automatically store
only the free random variables during sampling.
The likelihood still evaluates the terms it needs. After PyMC returns, the
runners compute the joint log likelihood for the retained posterior and
evaluate deterministics for the retained posterior and any saved warmup draws.
Observed random variables remain conditioned on their data during evaluation,
following PyMC's ordinary recording and transform conventions.
This keeps observation-sized deterministics out of the sampling buffers.
The linked Python runners and saved-input CLI sampling phase use the same
strategy, with the likelihood and reconstruction logged as separate passes.
Custom samplers, other backends and explicit recording options such as
callbacks or custom traces use their existing recording paths.

The returned trace contains all requested draws and derived outputs, so its
storage grows with chains, draws and observations. The model generates prior
draws and prior predictions together in a separate forward pass. Prediction,
serialization and diagnostics have their own memory costs. Other
sampling backends, explicit trace backends or sampling callbacks, requests to
include transformed variables and empty retained groups use the ordinary
recording path.

Burn discards only post-tuning retained draws, including the corresponding
sample statistics and log likelihood. Saved ``warmup_*`` groups retain their
complete tuning support, even when burn exceeds the number of tuning draws.
