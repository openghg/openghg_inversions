Surface CO₂/O₂ preparation pilot
================================

The experimental ``prepare_surface_site`` producer calculates CO₂ and O₂
responses for continuous observations and discrete flask fills without
constructing ``ModelScenario``. It supports O₂ mole fractions and explicitly
declared δ(O₂/N₂) in per meg. APO remains unsupported. Existing acquisition
defaults and the column and satellite preparation paths are unchanged.

Dependency and precision
------------------------

OpenGHG supplies ordinary release-time boundary sensitivities, observation alignment and
flux convolution. OGI owns centered boundary normalization and anomaly/mass
arithmetic. OGI requires OpenGHG 0.20.0 or newer. The lockfile uses the
0.20.0 release, which provides the bounded Numba operator:

.. code-block:: bash

   uv sync --locked

Surface tests exercise the installed provider. Missing required operations
fail explicitly.

Centered boundary provenance records
``boundary_operator_owner="openghg_inversions"``.
The operation uses native boundary/transport inputs, never rounded absolute
sensitivities, and records its arithmetic policy revision.

For centered preparation, OGI normalizes all four stable boundary curtains together, using an
explicit tolerance for their total raw mass versus unity. Choose that tolerance
from the footprint's justified numerical error. Nonfinite or negative weights,
zero mass, and mass outside the tolerance fail validation. Boundary coverage must
be declared by ``time_period`` interval starts. Concentrations and references are
converted to common units before subtraction. Centered preparation arithmetic uses float64; this cannot recover precision already lost in stored input.

Input validation
----------------

Owned views of raw observations, site transport, each source footprint, fluxes
and boundary conditions are checked against the corresponding OpenGHG structural
schemas at the preparation boundary. Standalone ``prepare_surface_site`` checks
all raw input roles before provider operations. Fresh acquisition checks raw
observations and transport per retained site before resolving observation bins,
then checks retrieved fluxes and boundaries once before calculating responses.
A shared dataset can serve more than one of these roles. Schema selection follows
the integrated, split resolved or legacy resolved fields being consumed. Valid
integer spatial labels remain accepted. Validation preserves borrowed payloads,
chunks and lazy auxiliary coordinates. Xarray and Pint own alignment and unit
conversion; scientific steps own coverage and weight policies.

Explicit source responses
-------------------------

Observations accept ``mf`` or the species name (``co2`` or ``o2``) as the primary
mole fraction. The four ancillary roles use the suffixes ``_error``,
``_repeatability``, ``_variability`` and ``_number_of_observations`` with either
prefix. Each role is resolved independently, so mixed names such as ``co2``
with ``mf_error`` are valid. Duplicate aliases for one role fail with the role
and variable names. Explicit errors remain available for subsequent preparation.

For supplied observations with another primary name, set
``observation_variable="measured_concentration"``. Ancillary aliases keep the
same fixed names; a custom primary does not introduce custom error aliases.
The selector must identify the only primary candidate. Unrelated extensions,
such as ``co2_quality_flag``, keep their names. Only a temporary validation view
renames the primary for the provider schema; prepared concentration fields use
``mf`` and its documented ancillary names.

With existing OpenGHG data wrappers or xarray datasets:

.. code-block:: python

   from openghg_inversions.inversion_data import prepare_surface_site

   site = prepare_surface_site(
       observations,
       footprint,
       {"biosphere": biosphere_flux, "fossil": fossil_flux},
       species="co2",
       transport={"biosphere": "time_resolved", "fossil": "integrated"},
       boundary_data=boundary_curtains,
       boundary_representation="centered",
       boundary_reference=400.0,
       boundary_reference_units="ppm",
       boundary_mass_tolerance=justified_mass_tolerance,
       output_units="ppm",
   )

Ordinary preparation is the default. Omit ``boundary_representation`` and the
reference arguments to obtain absolute ``bc_n/e/s/w`` contributions. Supply
``boundary_representation="centered"`` plus the reference to retain accurate
anomaly/mass operands instead. A reference alone never selects centered preparation.
Centered preparation requires a justified mass tolerance. The ordinary
producer uses raw curtain weights without joint mass normalization.

Configured CO₂ acquires centered operands when boundaries are enabled. During
scientific preparation it can reuse those operands directly, or reconstruct
absolute contributions with
:func:`~openghg_inversions.inversion_data.select_boundary_representation`.
Reconstructed absolute contributions retain the joint mass normalization of
the centered acquisition.

Each source and boundary contribution is calculated at native footprint release
times, then averaged to the chosen observation cadence. Each source is convolved
independently. Float32 native inputs with hourly lags starting at zero, a
shared grid and the same hourly timestamp phase use OpenGHG's blockwise
Numba convolution. Other supported time-resolved inputs use the legacy
convolution to preserve their alignment and precision. ``time_resolved`` includes both its
resolved history and its monthly residual; adding an integrated response for
that same physical contribution would double count it. Modes describe distinct
physical contributions, not inference state groups. ``fp_x_flux_sectoral`` retains
source and grid labels; ``fp_x_flux`` is its explicit source sum. Explicit surface
source labels are sorted. Response concentrations use observation units or the
explicit ``output_units``. Spatial axis order follows labelled inputs, with
``time`` placed last. Signed fluxes
are retained. Fluxes need regular declared validity, complete backward history
and complete calendar months containing the releases used by the resolved residual.
Resolved lag coordinates must be regular, nonnegative whole hours, with spacing
that divides 24 hours. Release and flux intervals remain whole hours; their
absolute timestamp phases may differ. The release/lag transport grid must fit
the provider rolling window and selected lag labels. Coarser flux intervals,
including two-hour flux on an hourly transport grid, are supported when their
cadence fits the resolved history window. A cadence longer than that window is
rejected because the provider would otherwise substitute monthly flux for the
resolved calculation. Gaps and inadequate coverage fail explicitly.

For distinct source footprints, pass a source-to-footprint mapping as the second
argument and supply ``site_footprint_data=...`` explicitly. That separate footprint
owns observation alignment, shared filter fields and boundary transport. Each
source response must match the resulting observations and spatial grid. A source
label or mapping order never chooses the site's boundary transport.

Inputs are borrowed. The producer owns shallow metadata containers around
provider calls; payload calculations remain lazy where supported. Provider
observation alignment can evaluate observation-validity masks to select rows.
Preparation and model materialization remain explicit execution boundaries.

Flask rows
----------

``sampling="flask"`` prepares discrete flask samples without averaging. Each
row needs datetime ``fill_start`` and ``fill_end``; the platform must be
``flask`` or ``surface-flask`` when given.

- The row is labelled by the footprint interval holding the fill midpoint, so
  a fill from 11:59:59 to 13:00:00 is labelled 12:00. Flooring the start time
  would give 11:00.
- Its transport is the mean of the footprint intervals the fill overlaps,
  weighted by overlap. An ICOS PAL fill from 12:30 to 13:30 takes half of each
  hour; hourly NAME footprints already average four releases per hour, so
  overlap weights are the available resolution. A zero-length fill takes the
  interval containing it.
- Source products and boundary operands are formed on those native releases
  and then weighted, exactly as continuous rows are formed before averaging.
  Each source must use the site's release times and fixed interval length.
  Time-resolved convolution retains regular support between sampled releases.
  The weights are returned as ``footprint_weight(time, footprint_time)``.
- The fill must lie inside the footprint record, and two rows may not share a
  label. Flask rows do not support ``retain_temporal_footprints``.

δ(O₂/N₂) in per meg
-------------------

``delta_o2_n2=DeltaO2N2Preparation(...)`` prepares O₂ rows that are
δ(O₂/N₂) observations in per meg, from any supplied dataset (#1137). OGI
forms δ itself:

1. **Observations** stay in per meg. Their calibration scale comes from the
   ``scale`` or ``calibration_scale`` attribute or from ``observation_scale``.
   It is never guessed: seek it from the data provider.
2. **Reference ratio.** ``R`` comes from the O₂ boundary product's
   ``delta_o2_n2_reference_ratio`` attribute or from configuration, with its
   source. ``R`` realises a named δ scale (``reference_scale``). Observations on
   another scale need a declared ``DeltaScaleConversion``, which OGI applies to
   the values and their errors. A missing ``R`` or scale, conflicting
   declarations, or a scale mismatch fail before any arrays are built.
3. **Boundary δ.** O₂ and N₂ are mixed through the jointly mass-normalised
   particle endpoints (a ratio of weighted means) and only then formed into
   δ. The N₂ policy is explicit: ``N2Curtain`` (curtains mixed like O₂),
   ``N2Station`` (a site series) or ``N2MassBalance`` (a constant N₂ share of
   the inert remainder, from a declared composition and boundary CO₂). The
   per-cell ``bc_n/e/s/w`` terms are a first-order split of the mixed δ and
   sum to it exactly; ordinary and centered representations are supported.
4. **Gain.** O₂ amount responses (ppm) are multiplied by
   ``k_O = 1e6 (R_b/R) / x_O2,b`` on each native release, once, before
   observation averaging; sources listed in ``n2_sources`` use
   ``k_N = -1e6 (R_b/R) / x_N2,b``. CO₂ exchange cancels.
5. **Declaration.** The prepared ``mf`` and site attributes carry the
   ``DeltaO2N2Declaration`` that ``prepare_co2_o2_inputs`` reads from the
   observations. The JSON in ``o2_observable`` contains the same declaration.
   The separate ``delta_preparation`` record includes the original and target
   scales, any conversion and the composition used for mass balance.

Use one ``bc_time_method`` for CO₂, O₂ and N₂. With ``"mean_age"``, each
curtain cell samples the interval containing the release time minus that
cell's particle age. The model mixes those concentrations with the same
particle weights before forming δ. With ``"release_time"``, all gases use
the release time.

For ``N2Station`` or ``N2MassBalance``, supply N₂ or CO₂ already computed
with the same timing, indexed by native release time. A mixed series has
lost the individual cell ages, so applying a single lag to it would give
a different result. For mean-age runs the series must carry
``attrs["bc_time_method"] = "mean_age"``. The prepared ``n2_boundary``
and CO₂ ``bc_mod`` arrays carry this attribute. An unlabelled series is
treated as release-time data.

The exact prior δ, ``mf_mod_exact``, is kept beside the linear
``mf_mod + bc_mod`` so the linearisation can be checked. When supplying
boundary sensitivity separately, pass only ``mf_mod`` as the O₂ prior forward
mean to count the boundary once. Each channel uses its own units, for example
ppm for CO₂ and per meg for O₂.

Retrieval and retained native flux
----------------------------------

``MergedData.from_options`` adds an opt-in beside the existing scenario route:

.. code-block:: python

   from openghg_inversions.inversion_data import MergedData, SiteOptions

   selectors = SiteOptions.from_inputs(
       sites=["MHD"], averaging_period="1h", inlet="10m", fp_height="10m",
       time_resolved=True,
   )
   merged = MergedData.from_options(
       species="co2", domain="EUROPE",
       start_date="2020-01-01", end_date="2020-02-01",
       site_options=selectors, flux_sources=["biosphere", "fossil"],
       surface_transport={"biosphere": "time_resolved", "fossil": "integrated"},
       use_bc=True, boundary_representation="centered",
       reference=400.0, reference_units="ppm",
       mass_tolerance=justified_mass_tolerance,
   )

Pass the appropriate store and dataset selectors for your installation. This
route delegates to ``acquire_surface_data`` and shares concrete observation and
footprint retrieval with the existing scenario route. It retains observation
averaging, calibration, inlet/height selection, missing-site handling, explicit
total observation errors and flux sanitation.

Acquisition retrieves retained observations and footprints before flux. It uses
one observation-role resolution, unit conversion and coarsest alignment per
retained site, reusing those arrays and native release bins for preparation.
It then combines the actual backward history and complete release-month residual
support across retained sites and sources. A 24-hour history is the usual case;
120-hour histories also use their actual lag coordinates. No fixed history cap
or preceding-month assumption is imposed. Legacy ``fp_HiTRes`` excludes its final
residual entry when deriving resolved history. Unused releases and dropped sites
do not enlarge the ordinary request. A history that crosses a month boundary
requires its actual preceding hours. Opt-in :ref:`co2-temporal-aggregation`
also requires complete months for the hourly lags used by that term. Those
extra flux hours serve temporal covariance only.

All sources are queried over the common required span so mixed integrated and
resolved modes can retain compatible native axes. Retrieval includes the
preceding declared intervals, including calendar labels offset from month or year
starts. The getter resolves one common effective span for all sources; when
period metadata are absent, a returned cadence can trigger one bounded common
earlier request without applying source padding again.
The ordinary native flux support is retained for forward modelling, basis
fitting and reporting. With ``retain_temporal_footprints=True``, the site
dataset also carries ``fp_temporal_aggregation`` in ``s m2 / mol`` with
dimensions ``(temporal_footprint, time, lat, lon, temporal_lag)``.
Sources using the same hourly footprints share a slice at the position
specified by ``temporal_source_footprint``. The ``temporal_lag_count``
coordinate records each footprint's valid length on the lag axis, in hours
from zero. Preparation requires finite footprint values within those lags.
Additional full-month flux retrievals have their own selected identities in
``merged.provenance.temporal_flux``. Saved CO₂ preparation records the flux
identities used by the temporal term under
``provenance["native_preparation"]["temporal_flux"]``. Explicit surface native
prior-flux reporting sorts source labels and converts to the first sorted
source's flux units. Default acquisition retains source insertion order.
Older-inventory relabelling and climatological year reuse are disabled.

When a boundary period is declared, both acquisition routes include the interval
governing a mid-period start and preserve its native timestamp.

Surface boundary timing defaults to ``bc_time_method="release_time"``. Set
``bc_time_method="mean_age"`` in ``[data.acquisition]`` for configured CO₂,
or pass it to ``MergedData.from_options``, ``acquire_surface_data`` or
``prepare_surface_site``. With mean-age timing, each native curtain cell
uses the boundary interval containing its release time minus its stored
fractional ``mean_age_particles_<d>``. This works with ordinary and
centered surface boundaries. Ages must carry duration units and the
curtains must cover all positive-weight lagged times. Fresh acquisition
extends boundary retrieval to cover the earliest such time. The
``ModelScenario`` route supports release-time timing only.

Surface products record ``bc_time_method`` and boundary projection copies it
onto ``H_bc``, ``H_bc_anomaly`` and ``H_bc_mass``. Linked CO₂/O₂ preparation
requires all channels' boundary inputs to declare the same timing, or none to
declare it; supplied provenance must agree and cannot label undeclared inputs.
Ordinary mean-age operands convert scaled particle weights, such as percent,
to fractions, and accept sparse weights. Configured CO₂ preparation requires
merged site data to record ``bc_time_method``; prepare older merged data again.

For legacy footprints that lack height units, surface preparation assumes
metres when the indexed height levels match a metre-labelled curtain grid
and the declared vertical-coordinate conventions agree. It warns and stores
the assumption with the site's boundary provenance. Supply explicit footprint
height units when the levels differ.

Selected identities are captured at retrieval in owned wrapper metadata while
borrowing the datasets. Preparation combines those facts with transport metadata
and serializes provenance once. Combined observation versions remain unknown
when retrieval did not preserve them; combined footprint identifiers retain their
order.

The surface preparation policy revision records the scientific ordering: form
native source products before averaging onto observation bins. It is independent
of prepared-input schema versions and manifest format versions, which describe
serialized artifacts.

Fresh acquisition requires compatible native source axes for retained-flux
reporting. Standard/multisector scientific preparation of a supplied surface
``MergedData`` applies the same exact-axis policy, converting units before
stacking or summing. Mixed-cadence observation-space responses can be calculated
with ``prepare_surface_site``; they do not yet define a common native reporting
axis or an affine flux companion. Supply an independently justified native
representation before using such products. For a full CO₂ preparation on a
common native grid, see :ref:`co2-configured-preparation`.

.. _surface-centered-boundary-contract:

Centered preparation handoff
----------------------------

See :doc:`centered_boundary_conditions` for definitions of the anomaly and
mass operators, their mathematical relation to the absolute boundary response,
and pseudocode for native curtain products, spatial projection and period masks.

Apply supported observation selection first, then derive missing observation
errors with ``prepare_observation_errors`` on the retained population. Explicit
existing errors remain unchanged. Project the native ``bc_anomaly_*`` and
``bc_mass_*`` arrays through the same chosen BC basis using ``bc_sensitivity`` or
``build_sensitivities``. Their outputs are ``H_bc_anomaly`` (A), ``H_bc_mass`` (M)
and scalar ``bc_reference`` (c). They retain spatial BC labels through gathering.
``bc_reference`` stores the supplied physical reference converted to the
observation concentration units, or to ``output_units`` when specified in
``prepare_surface_site``. The reference must agree across sites within a tracer.

The source-neutral adapter accepts these projected operands (choose the summed
response for a shared source-scaling field, or a compatible source-resolved
flux basis for separate fields):

.. code-block:: python

   from openghg_inversions.basis._helpers import bc_sensitivity
   from openghg_inversions.inversion_data import prepare_rhime_inputs_from_xarray
   from openghg_inversions.models.fixed_ou import fixed_ou_mismatch_covariance
   from openghg_inversions.rhime.co2 import prepare_co2_inputs
   from openghg_inversions.rhime.preparation import filter_observations, prepare_observation_errors

   selected, retained_selectors = filter_observations(
       {"MHD": site}, selectors, filters=["daytime9to5"],
   )
   with_errors = prepare_observation_errors(selected, averaging_error=True)
   projected = bc_sensitivity(with_errors, chosen_boundary_basis)
   canonical = prepare_rhime_inputs_from_xarray(
       {name: data.drop_vars("fp_x_flux_sectoral") for name, data in projected.items()},
       basis_functions=chosen_flux_basis, averaging_period="1h",
   )
   # The reduction must describe these same observations, states and sources.
   # The low-rank rank rule needs a reference mismatch covariance chosen for the run.
   observations = canonical.inv_inputs
   reference = fixed_ou_mismatch_covariance(
       observations["mf"], observations["mf_error"], fixed_site_amplitudes=2.0, amplitude_units="ppm",
   )
   prepared = prepare_co2_inputs(canonical, coherent_reduction, reference_covariance=reference)
   prepared.save("centered-co2.nc")

Selection filters preserve aligned operands and scalar references. Preparation
owns the spatial ``bc_basis`` selection (built-in ``"NESW"`` or explicit ``paths``);
frequency and anchor belong to the model. Both representations are written in
generic format version 3 with an explicit representation field. Known ordinary
raw-v2 files remain readable; retired baked-v1 and ambiguous centered-v2 files
must be regenerated. See :doc:`prepared_format_support` for the exact map.
Old rounded ``H_bc`` alone cannot recover accurate centered operands.

Standalone CO₂ and linked CO₂/O₂ prepared inputs support saving and reopening
both ordinary boundaries and centered operands, in the current dedicated
prepared-input schemas (version 3 for CO₂, version 6 for linked CO₂/O₂). Older
internal artifacts must be prepared again. See :doc:`prepared_format_support`
for supported formats.

The additive-Gaussian and cached fixed-OU CO₂ and linked CO₂/O₂ routes bind raw
operands to BC periods at model construction. Their model-facing runners accept
boundary choices, whose ``frequency`` and ``anchor_time`` set the periods. Direct
builders take boundaries already bound to the fit's observations (in linked
models, a mapping keyed by tracer).
Configured and supported saved routes select the same choices in their
boundary configuration, for example:

.. code-block:: toml

   [model.boundary]
   enabled = true
   frequency = "1D"
   anchor_time = "2020-01-01"

Period choices apply to both raw ordinary sensitivities and centered operands,
using the same selection and period masks. A saved raw preparation can be reused
with different supported periods. Already-expanded sensitivities cannot be
reinterpreted with a period override. Linked channels use one shared
period/anchor choice and must agree when both specify it. Their tables are
``channels.co2.boundary`` and ``channels.o2.boundary``. Anchors apply to fixed
durations and must be omitted for calendar-month periods.

Native observation labels select boundary rows. When observations carry a
``time`` coordinate, it determines period membership and replaces auxiliary
boundary timestamps. Boundary times that also serve as indexed row labels must
agree with the observation timestamps; conflicting values raise an error.

Centered inference supports the additive-Gaussian recipe, ordinary fixed-OU
likelihoods with fixed or inferred amplitudes, and inferred-amplitude fixed OU
using the matched cached sampler. Both multiplicative and additive BC priors
can use numerical centering; a linked model can retain multiplicative CO2
boundaries while fitting additive O2 corrections. Set PyTensor precision
before starting the process. See :doc:`co2_boundary_corrections` for the
requirements of each centered boundary choice.

The concrete CO2 builder accepts ``likelihood_builder=None`` for the default
additive-Gaussian likelihood or the exact
:func:`~openghg_inversions.models.fixed_ou.add_fixed_ou_gaussian_likelihood`
function when a centered ``boundary`` is supplied. Arbitrary callbacks and wrappers
around the built-in function are rejected before graph construction, matching the
prepared-input runner's supported centered policy. Custom likelihood callbacks
remain supported when the boundary is absolute or absent. Standard and multisector model builders still reject centered inputs;
their preparation operations can produce the reusable canonical handoff shown
above.

For the original BC coefficients b, the centered likelihood uses
``q = c * M @ ones``, ``y_centered = y - q`` and
``mu_centered = flux + A @ b + c * M @ (b - ones) + offset``.
This preserves the original coefficients, priors, fixed states, errors and
covariance, including constant curtains and bases that do not partition unity.
BC and total concentration deterministics stay absolute. The recipe's trace
annotation restores observed and predictive ``y`` to absolute concentrations
once, using retained reference shifts; replay does not need to rebuild the model.
The supported recipe runners perform this annotation automatically. Callers composing
PyMC operations directly must restore sample coordinates, then call
:func:`~openghg_inversions.postprocessing.boundary_outputs.restore_absolute_predictives`
before serialization or postprocessing.

The cached sampler preserves the physical BC variables and their priors. Only
its private quadratic uses active coefficients ``b_active - 1`` and design
``(A + c * M)[:, active]``. Its fixed BC term is
``A @ b_star + c * M @ (b_star - ones)``, where ``b_star`` is one for active
states and the physical fixed value otherwise. This term uses the full operands
before removing zero design columns. Sampled flux and offset designs retain
their usual coefficients. Both amplitude and state updates use the centered
residual; the OU and aggregation covariance are unchanged.

A small offline example creates its own inputs, performs a coherent reduction,
saves/reopens preparation and restores absolute prior predictions:

.. code-block:: bash

   python -m examples.surface_centered_pilot /tmp/surface-pilot

The pilot is tracked in `issue 957
<https://github.com/openghg/openghg_inversions/issues/957>`_. Wider adoption of
configured coherent preparation, public provider APIs, alternative O₂ observables
and native mixed-cadence reporting remain separate work.
