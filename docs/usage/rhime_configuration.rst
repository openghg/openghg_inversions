Advanced RHIME configuration
============================

Use this reference when inspecting a resolved request, applying overrides, or
forwarding configuration values in a custom Python runner. For a first complete
inversion, start with the :doc:`standard tutorial <rhime_standard_tutorial>` or
:doc:`multisector tutorial <rhime_multisector_tutorial>`. The
:doc:`RHIME reference <rhime>` describes vocabulary and prepared inputs;
:doc:`customising_rhime` explains how to adapt the scientific preparation stages.

Inspecting the resolved request
-------------------------------

Standard and multisector runners resolve their effective options before
acquisition. Use ``RhimeConfig.from_params`` to inspect the same choices without
retrieving observations, building a model or sampling.
The returned ``RhimeConfig`` is the complete requested configuration:

* ``data`` is one ``DataConfig`` containing
  ``species``, ``domain``, dates, stores, basis, filtering and observation-error settings.
  ``data.site_options`` is one public ``SiteOptions`` record containing complete
  aligned tuples of requested sites and their selectors.
* ``model`` is the existing ``RhimeModelSpec`` containing sectors, priors,
  likelihood and other scientific model choices.
* ``output`` is the existing ``RhimeOutputSpec`` describing final products,
  destinations, naming and save choices.
* ``sampler`` is the existing ``RhimeSampler`` with resolved sampling settings.
  It executes inference only when supplied a completed model. Its implementation
  lives in ``inference.sampling``; the established RHIME imports remain valid.

Sampler options cannot override model-owned coordinates: ``coords`` and ``dims``
inside ``sample_kwargs["idata_kwargs"]`` or
``posterior_predictive_kwargs["idata_kwargs"]`` are rejected, even if empty. Register
coordinates and dimensions when constructing the model instead. Posterior
``sample_kwargs["var_names"]`` overrides are also rejected at the sampler boundary;
posterior-predictive variable selection remains supported. This rule also
applies when constructing or directly invoking ``RhimeSampler``.

For example, a scalar period broadcasts across the effective requested sites:

.. code-block:: python

   from openghg_inversions.rhime import RhimeConfig

   options = {
       "species": "ch4",
       "sites": ["tac", "MHD"],
       "averaging_period": "1h",
       "domain": "EUROPE",
       "start_date": "2019-01-01",
       "end_date": "2019-01-02",
       "flux_sources": ["total-ukghg-edgar7"],
       "output_name": "inspect-request",
       "output_format": "none",
       "mismatch_model": "fixed_error",
   }
   config = RhimeConfig.from_params(options, multisector=False)
   assert config.data.site_options.sites == ("TAC", "MHD")
   assert config.data.site_options.averaging_period == ("1h", "1h")

The constructor accepts canonical option names and applies established defaults,
validation and site expansion beside the configuration it creates. It does not
translate deprecated spellings or emit their deprecation warnings. Pass an
inspected configuration to the matching runner to execute it without resolving
its options again:

.. code-block:: python

   from openghg_inversions.rhime import run_standard

   result = run_standard(config=config)

For multisector requests, construct with ``multisector=True`` and use
``run_multisector(config=config)``. Supply ``prepared=prepared`` to reuse
canonical inputs with the same resolved configuration, bypassing acquisition and
preparation. An explicit ``data.split_by_sectors`` value must match the selected
recipe; omitted values inherit it. Saved standard and multisector preparations
with a conflicting recorded layout are rejected before numerical inputs are
loaded. A resolved ``config`` cannot be
combined with ``config_file`` or raw configuration keyword arguments. Python
execution inputs such as ``merged_data`` and a custom ``likelihood_builder``
remain separate arguments; a custom likelihood still requires the resolved
request to have ``mismatch_model=None``.

``averaging_period=["1h", "1h"]`` resolves to the same period tuple.
An explicit ``["1h"]`` sequence for these two sites raises ``ValueError``
before acquisition. Optional selectors retain their existing meanings:
``time_resolved=None`` remains unspecified for each site, and supported inlet
slices are preserved. Empty or case-insensitively duplicate site requests and
incorrect selector lengths are rejected at resolution.

``DataConfig.from_params`` resolves acquisition/preparation choices independently.
Grouped mappings use ``data``, ``model``, ``sampler`` and ``output``; the unshipped
``preparation`` group is not an alias. Runners select acquisition arguments from
``config.data`` and pass the acquired handoff with separately selected named
arguments to scientific preparation. Preparation never retrieves data or exports
a basis itself.

``bc_freq`` and ``bc_freq_anchor`` belong to ``model``. Omitted frequency means
one BC period; an omitted anchor uses the requested start date, whereas explicit
``None`` uses the earliest retained observation timestamp. ``min_error`` and
``min_error_options`` belong to the selected likelihood in ``model``. The
pollution-event likelihood always uses its floor; additive sigma uses it only
with ``use_minimum_error_floor=True``. Fixed-error and custom likelihoods do not
accept these built-in floor options. Flat INI options are routed to these owners;
placing them in a grouped ``data`` mapping is an error.

Prepared inputs retain raw spatial BC sensitivities and ordinary observation
data. Different compatible frequencies or floor choices reuse that preparation.
Named floors are estimated after unusable observation rows are dropped, so they
can differ from historical estimates made before row removal. Scalar and
per-site floors retain their concentration units. The model boundary computes
only the operands selected by its active components, together with enabled priors.

INI files and overrides
-----------------------

For an INI file, read its options and resolve the effective request explicitly:

.. code-block:: python

   from openghg_inversions.rhime import RhimeConfig, read_rhime_ini

   options = read_rhime_ini("rhime.ini")
   options.update(sites=["TAC", "MHD"], averaging_period="1h")
   config = RhimeConfig.from_params(options, multisector=False)

``read_rhime_ini`` returns decoded options. It does not require a complete run,
choose a recipe, apply overrides, translate deprecated names or expand shorthand.
The current reader flattens section options into bare names and uses the first
occurrence when a name repeats across sections. Other frontends need not adopt
those INI conventions.

Runners combine file options and winning keyword overrides, extract their own
recipe-specific choices, then resolve the remaining request once. Shorthand
stays available until that last step: changing sites or averaging periods before
resolution expands the final values together. The resulting ``config`` can be
passed to a runner without resolving again.

``RhimeConfig.from_params`` is the single construction entry point; the former
``resolve_rhime_config`` wrapper and historical dictionary-returning
``params_from_config`` adapter are removed. Runner frontends, staged commands
and acquisition accept canonical names and reject historical spellings before
scientific work. No alias translation or deprecation warnings remain at these
boundaries. Unknown names are rejected in every group. Applicable values use
ordinary validation against their owner's supported choices; known inactive
values remain deferred until the consuming phase. Use ``x_prior``,
``output_name`` and ``flux_sources``.
Every explicit ``use_tracer`` occurrence is unsupported regardless of value;
omission remains valid. Modern callers use ``read_rhime_ini``, apply overrides,
then construct ``RhimeConfig``. See :doc:`legacy_and_migration` for mappings.

Basis artifact defaults and the 0.8 transition are described below; a redesign
of the INI sections remains a separate decision.

Flux selectors and deprecations
-------------------------------

``flux_store`` selects the OpenGHG flux store (default ``"user"``).
``flux_domain`` selects the source flux dataset's domain, defaulting to the
footprint ``domain`` when omitted or ``None``. It does not inherently select
a nested inner domain. Nested preparation uses ``inner_flux_store`` (default:
outer flux store) and ``inner_flux_domain`` (default: inner footprint domain,
independent of the outer flux-domain selector).

The historical spellings ``emissions_store``, ``emissions_domain``,
``inner_emissions_store`` and ``inner_emissions_domain`` are unsupported at
runner and acquisition boundaries, including when their canonical replacement
is also supplied. Use only the corresponding ``flux_*`` names.

Basis paths, support maps and compatibility
-------------------------------------------

``basis_path`` selects one exact retained ``BasisFunctions`` artifact, with an
arbitrary filename ending in ``.nc`` or ``.zarr``. Omit it to generate a basis
with ``basis_algorithm`` and ``nbasis``. Alternatively,
``basis_partition_path`` selects an exact file containing a labelled ``basis``
partition; this valid scientific representation does not require historical
case/glob selection. For multiple labelled partition files, use the nonempty
``basis_partition_paths`` collection. Files are sorted by path before loading;
the first sorted file supplies the reference coordinates. Select only one of
``basis_path``, ``basis_partition_path`` and ``basis_partition_paths``. Nested
inner preparation has the equivalent mutually exclusive ``inner_basis_path``,
``inner_basis_partition_path`` and ``inner_basis_partition_paths`` options.

``basis_output_path`` is an optional
exact destination, including the filename; it is not an output directory or an
enable flag. Full and staged runners preserve this destination, including paths
outside a preparation checkpoint directory.

A selected retained artifact supplies its operator and metadata to new
preparation. The runner resolves current native prior flux once after filtering
and binds it with ``BasisFunctions.reuse_operator``; the saved flux payload is
not read. Generated-basis weights come from the filtered sites' responses
(see :ref:`generated-basis-weights`), while retained flux includes all runtime
sources.
These resolved arrays are local scientific inputs, not configuration fields.
``BasisFunctions.load`` has a separate reconstruction contract: it restores the
complete saved basis with its saved prior, without acquisition. See the
:doc:`modern preparation example <customising_rhime>`.

``landsea_path`` and ``outer_regions_path`` select exact scientific support
files. ``RhimeConfig.from_params`` resolves options without opening scientific
data. The application preparation boundary loads selected maps before
acquisition, then passes labelled ``landsea_classes`` and ``outer_regions``
arrays to ``prepare_basis``. This function returns the scientific basis without
writing an export and no longer accepts ``output_path``. Runners explicitly
save it through ``BasisFunctions.save`` when ``basis_output_path`` is requested,
then retain the selected export path in metadata. The application helper
``rhime.preparation.resolve_basis_inputs(config.data)`` loads these scientific inputs.
Historical case/directory selectors are unsupported. Modern runners reject ``fp_basis_case``, ``basis_directory``,
``bc_basis_case`` and ``bc_basis_directory`` before acquisition; resolved requests
contain explicit selections. The numerical functions do no file discovery.
When the selected algorithm needs a packaged support map, the application
resolves omitted support paths to that exact domain's packaged resources.
Explicit paths take precedence; missing files do not fall back to defaults.
Unavailable domain resources raise before acquisition, without substituting
another domain or creating directories. Algorithms that do not need a map
do not require its packaged resource.

To select a packaged resource explicitly from Python:

.. code-block:: python

   from openghg_inversions.basis import packaged_basis_support_path

   options["landsea_path"] = packaged_basis_support_path("landsea", "EUROPE")
   options["outer_regions_path"] = packaged_basis_support_path("outer_regions", "EUROPE")

These resources support basis construction. Country reporting is a separate
operation: supply ``country_file`` for ``basic`` or ``paris`` country reporting.
Standard full runs call
``rhime.validate_standard_output_resources(config.output)`` before acquisition or
inference. This checks country resources and requires ``output_path`` for PARIS
and legacy products. Staged standard postprocessing applies the same check before
loading samples. Direct callers of ``postprocess_standard_outputs`` must perform
this check first. Multisector full and saved runs call
``rhime.validate_multisector_output_resources`` before acquisition/inference or
sample loading; PARIS products require ``output_path``. Nested routes retain
``rhime.validate_output_resources``, which checks country resources without
requiring a written-product destination. Preparation-only workflows do not
require reporting resources. Packaged tutorial fixtures remain usable when
explicitly selected.

Saving a basis writes the retained modern artifact. Basis artifacts are
independent of the final inversion product's ``output_format``.

Historical ``fp_basis_case`` / ``basis_directory`` discovery, directory-style
basis outputs and flat basis writing are not supported. The
``basis.compatibility`` module and its ``make_basis_functions`` and
``load_basis_functions`` adapters have been removed; call ``prepare_basis``
with exact paths and resolved maps. Migrate a case/directory pair to an
explicit artifact and output destination::

   # Before: fp_basis_case="monthly", basis_directory="/data/bases"
   #         basis_output_path="/data/generated" (historical directory)
   options["basis_path"] = "/data/bases/selected-month.nc"
   options["basis_output_path"] = "/data/generated/my-retained-basis.zarr"
   options["landsea_path"] = "/data/maps/classes.nc"

Generated bases use :ref:`retained observation responses <generated-basis-weights>`.
All runtime sources are retained. A selected saved basis takes precedence over
generation.

Boundary-condition basis options form one nested ``bc_basis`` group with
``paths``, ``algorithm`` and ``split_height`` fields. Python requests and JSON
parameter files give it as a mapping, and saved preparation manifests record it
the same way::

   options["bc_basis"] = {"algorithm": "twelve-region", "split_height": 3000.0}

INI files keep the flat spelling ``bc_basis_<field>``, for example
``bc_basis_algorithm = "NESW"``; the INI reader nests these names. Flat names in
Python requests, JSON parameter files and older manifests are still accepted
with a ``DeprecationWarning``. Giving the same group in both forms is an error.
A nested override, such as ``{"bc_basis": {"split_height": 2.5}}``, replaces only
the fields it names.

For file-backed boundary conditions, select exact files with
``bc_basis={"paths": ("/data/bc/january.nc", "/data/bc/february.nc")}`` (a
one-file collection is also supported). The runner loads every selected file before
acquisition and passes a labelled ``bc_basis`` dataset to sensitivity
construction, preserving time combination and alignment. Missing or unreadable
selected files fail before acquisition. Scientific sensitivity functions accept
resolved data, not ``bc_basis_case`` or ``bc_basis_directory`` discovery options.

``bc_basis={"algorithm": "NESW"}`` selects the built-in calculation and is the
canonical default. It uses acquired directional boundary contributions without
reading a basis file; scientific calls receive the ``nesw_basis`` builder,
which is also their default. Exact
``bc_basis.paths`` take precedence over the algorithm, whose value is then
inactive. Selected files fail on read errors rather than falling back to NESW.
``use_bc=False`` skips BC basis resolution and loading, including selected files.
Supported names are still validated; inactive algorithm values are deferred.

``country_directory`` is removed from run configuration in 0.8 and is rejected
before acquisition. Replace it with ``country_file`` for reporting,
``landsea_path`` for land/sea classes, or ``outer_regions_path`` for fixed outer
regions. Reporting maps remain explicit: ``domain`` never selects a reporting
``country_file``. See :doc:`legacy_and_migration` for the migration schedule.

.. _region-constrained-basis-classes:

Region-constrained basis classes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``basis_algorithm = "region_constrained"`` fits basis regions separately inside
each class of a class map, so no region crosses a class boundary. Each distinct
non-missing map value is one class. The nested ``region_classes`` group selects
the map with up to three fields:

``path``
   Exact NetCDF class map, such as a land/sea map, a raw multiclass country or
   region map, or a direct mask. When omitted, the land/sea map is used, as for
   ``weighted`` generation: ``landsea_path`` when set, otherwise the domain's
   packaged map.
``variable``
   Class variable in the map. When omitted, ``country`` is read if present,
   otherwise ``region``, as for reporting country files.
``unmapped_values``
   Class values, such as an ocean code, treated like missing cells: they stay
   outside every generated region and receive basis label ``0``.

Python requests, JSON parameter files and saved manifests give the group as a
mapping, or pass a :class:`~openghg_inversions.basis.options.RegionClassOptions`::

   options["basis_algorithm"] = "region_constrained"
   options["region_classes"] = {"path": "/data/maps/country_EUROPE.nc", "unmapped_values": [-1]}

INI files spell the same fields flat, as for ``bc_basis``:

.. code-block:: ini

   [INPUT.BASIS_CASE]
   basis_algorithm = "region_constrained"
   nbasis = 100
   region_classes_path = "/data/maps/country_EUROPE.nc"
   region_classes_unmapped_values = [-1]

Omit ``region_classes`` entirely to constrain by the land/sea map.
``rhime.preparation.resolve_basis_inputs(config.data)`` reads the class map
before acquisition and passes it to ``prepare_basis`` as ``region_classes``.
The result is the same basis as calling ``prepare_basis(region_classes=...)``
directly with that map, after the unmapped values are made missing. The map
may cover a larger grid than the flux; fitting selects the flux grid.

A selection is rejected when generating with another algorithm, and is
inactive when a saved basis (``basis_path`` or a partition) is selected, so one
file can switch between generating and loading. Unknown fields and invalid
values fail during configuration. A missing or unreadable map, an absent
variable, or a map with no mapped cells fails before acquisition.

For fixed InTEM outer regions with independent inner classes, also set
``fix_basis_outer_regions = True``, with ``outer_regions_path`` or the packaged
outer map. Each outer region stays one fixed basis region. The class map
subdivides only the inner region, and ``nbasis`` counts the inner regions; the
total state count also includes the fixed outer regions.

Nested runs select the inner grid's classes independently with
``inner_region_classes``; see :doc:`nested_domains`. CO₂ preparations take the
same fields as a ``[data.preparation.basis.region_classes]`` table; see
:doc:`co2_models`.

.. _twelve-region-boundary-basis:

Twelve-region lateral boundary basis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Select ``bc_basis={"algorithm": "twelve-region"}`` to divide each native N/E/S/W
curtain into two lower horizontal halves and one upper region::

   options["bc_basis"] = {"algorithm": "twelve-region", "split_height": 3000.0}

In the ``[INPUT.BASIS_CASE]`` INI section, use the flat spelling::

   bc_basis_algorithm = "twelve-region"
   bc_basis_split_height = 3000.0

``bc_basis.split_height`` is a finite number in the native ``height`` coordinate's
units; it defaults to 3000. No unit conversion or vertical-datum conversion is
performed. Inspect the acquired coordinate metadata before choosing a physical
threshold. With a height coordinate in kilometres, a 3 km split requires
``split_height=3.0``.

The default follows the archived feasibility prototype's native-coordinate
threshold of 3000. The prototype's height coordinate had no units or AGL/ASL
datum metadata; its physical interpretation remains unverified. Motivation
comes from the lower/upper boundary distinction in
`Arnold et al. (2018), section 2.6 <https://acp.copernicus.org/articles/18/13305/2018/>`_
and the 3 km division in
`Manning et al. (2021), section 2.3 <https://acp.copernicus.org/articles/21/12739/2021/>`_.
This twelve-region geometry is an adaptation: Manning describes eleven
boundaries and a 3 km above-ground division. This selector does not implement
that exact InTEM scheme or establish an above-ground datum for NAME inputs.

For each direction, cells with ``height < bc_basis_split_height`` are lower;
equality belongs to the upper region. The horizontal split is the arithmetic
midpoint of the minimum and maximum native coordinate centres, rather than the
middle array index. On north/south curtains use longitude: ``lower_first`` is
west of the midpoint and ``lower_second`` includes the midpoint and everything
east. On east/west curtains use latitude: ``lower_first`` is south and
``lower_second`` includes the midpoint and everything north. Ascending and
descending axes follow the same geographic assignment. All native lateral
heights above the split are retained, with no 8 km cutoff and no top boundary.
Each curtain cell has exactly one unit mask; no overlap or uncovered cells occur.
A coarse grid or a split outside the height range can leave some regions empty.

Region order is ``n_lower_first``, ``n_lower_second``, ``n_upper``, then the same
three suffixes for ``e``, ``s``, and ``w``. Coordinate values and their attributes
are retained. Basis and projected sensitivity attributes record the geometry
and split height, native coordinate units/datum (``unspecified`` when absent),
and horizontal midpoints; saved preparation retains this provenance.

For direct scientific preparation, build a serializable basis from the native
site curtain coordinates and pass it through the existing projection route:

.. code-block:: python

   from openghg_inversions.basis import twelve_region_basis
   from openghg_inversions.basis._helpers import bc_sensitivity

   basis = twelve_region_basis(site_dataset, split_height=3000.0)
   projected = bc_sensitivity({"SITE": site_dataset}, bc_basis=basis)["SITE"]
   basis.to_netcdf("twelve-region-basis.nc")

The configured selector builds each site's geometry on its acquired grid.
It applies the same masks to absolute ``H_bc`` or centered anomaly/mass operands
``H_bc_anomaly`` and ``H_bc_mass``. The scalar concentration reference
``bc_reference`` is preserved. Summing each parent's three columns recovers its
NESW column; normalized mass sums to one across all twelve regions. Geometry
is independent of ``bc_freq`` and the chosen prior. Independent child
coefficients change prior covariance; tying each parent's children recovers
the NESW response. File selection still takes precedence and ``use_bc=False``
still bypasses basis preparation.

Site selectors and retained observations
----------------------------------------

``SiteOptions``, exported from ``openghg_inversions.inversion_data``, also works
without a complete configured run. Its ``from_inputs`` factory expands external
shorthand and normalizes selector labels; direct construction accepts complete
aligned values and checks their structural alignment. For example:

.. code-block:: python

   from openghg_inversions.inversion_data import SiteOptions

   selectors = SiteOptions.from_inputs(
       sites=["tac", "MHD"], averaging_period="1h"
   )
   assert selectors.sites == ("TAC", "MHD")
   assert selectors.averaging_period == ("1h", "1h")

Direct retrieval APIs retain their scalar shorthand without requiring model,
output or sampler settings. The acquisition-and-preparation convenience function
``prepare_rhime_inputs`` has been removed. For a complete inversion, use
``run_standard``; for custom preparation, call ``acquire_merged_data`` (or
``MergedData.from_options``) followed by ``filter_observations``,
``prepare_observation_errors``, ``openghg_inversions.basis.prepare_basis``,
``build_sensitivities`` and ``assemble_inputs``. These steps take the
acquired per-site datasets and ``SiteOptions`` and return new mappings; the
acquired ``MergedData`` never carries derived errors or filtered data.
``averaging_error`` is a preparation choice: missing ``mf_error`` is derived
from repeatability/variability after observation-selection filtering. Fallback
estimates use only retained observations; rejected observations do not
contribute through concentration spread or error median. Existing custom errors
remain authoritative. ``averaging_period`` selects OpenGHG acquisition/resampling.
The historical six-tuple retrieval wrapper is removed; use
``MergedData.from_options`` for fresh acquisition from resolved selectors.
Acquisition stays in memory; persist completed ``PreparedInputs`` for reuse.
Runners reuse a supplied ``merged_data`` handoff before acquisition, bypassing
store access. Before preparation, the merged owner checks known species, domain,
date bounds and source layout against the request. Conflicts, including changed
acquisition windows, raise without relabeling or selecting observations.
Recorded selectors remain authoritative; unknown historical facts stay unknown.
See :doc:`customising_rhime` for in-memory acquisition and :doc:`rhime` for saving
and loading prepared inputs.

The requested configuration contains no acquired/prepared handoff.
Merged and prepared handoffs describe the sites retained by acquisition and
filtering. If only TAC remains from a TAC/MHD request, the configuration
continues to name both sites while the prepared handoff names TAC. Runners bind
retained sites and periods into scientific outputs and pass model and output
choices separately. A supplied compatible merged handoff keeps its own
authoritative site options. The :doc:`prepared-input API <rhime>` remains independent of ``RhimeConfig``.

Forwarding resolved values in custom runners
--------------------------------------------

Given an acquired ``merged`` handoff, copied runners can select explicitly named
values for an ordinary keyword call:

.. code-block:: python

   from openghg_inversions.rhime import filter_observations, prepare_observation_errors

   merged.validate_for_preparation(
       **config.data.select("species", "domain", "start_date", "end_date", "split_by_sectors")
   )
   filtered, site_options = filter_observations(
       merged.site_data, merged.site_options, **config.data.select("filters", "filter_options")
   )
   filtered = prepare_observation_errors(filtered, averaging_error=config.data.averaging_error)

``filter_options`` maps filter names to keyword options. For example,
``filter_options = {"local_influence": {"window_size": 5, "threshold": 0.15}}``
selects the 5×5 window and 0.15 local-ratio threshold used in the WUR25
verification-games campaign; omitted options keep each filter's defaults
(5×5 and 0.10 for ``local_influence``). ``local_influence`` reads cached
``local_ratio_{n}x{n}`` series when present, so it can run without ``fp``;
compute them with ``openghg_inversions.filters.local_ratios`` on the
whole-domain footprint, before any nested-domain masking.

``config.data.select(*names)`` returns a fresh dictionary of the named attributes.
Use ``config.model`` and ``config.output`` for their separate owners;
``RhimeConfig`` has no global ``select`` API.
Values are borrowed: mutable mappings and objects are shared with ``config``.
Selection does not normalize, validate, copy nested values or serialize settings;
an unknown attribute raises ``AttributeError``. Scientific stages still accept
named keyword arguments and can be called without configuration. Their former
positional ``data_args`` mappings have been removed. Supply the required basis
identity/source arguments, sensitivity source arguments and resolved BC basis,
and assembly domain/start date by keyword; the API reference lists each function's signature.

Changing and persisting configuration
-------------------------------------

Apply external overrides to the raw options before ``RhimeConfig.from_params``,
after reading the INI file when applicable. ``dataclasses.replace`` is suitable
only for already coherent resolved changes: it does not recompute dependent
defaults or reconcile model/output fields when dates, sources or other shared
choices change.

The configuration record is frozen; its existing mapping and sampler members
remain mutable. Resolution leaves caller options unchanged, and retained-site
selection leaves the requested configuration unchanged. Configuration
serialization and an INI writer are deferred to
`Issue 814 <https://github.com/openghg/openghg_inversions/issues/814>`_.
Standard saved sampling checks scientific compatibility with preparation,
allowing compatible model choices to change without full-configuration equality.
For persisted workflows, see :doc:`staged_workflow`: version 0.8 does not
support staged artifacts produced by 0.7; consume them with 0.7 or regenerate
them with 0.8. Configuration resource and output paths resolve from the invocation
working directory in both full and staged execution, including INI/JSON values
and explicit overrides. Runners forward absolute resource and export paths
downstream; absolute inputs keep their destinations. Manifest dependency references
remain relative to the declaring manifest. Filesystem fields are declared as ``Path`` types,
including optional paths and collections such as ``bc_basis_paths``. Frontends
accept path strings and convert only these annotated fields; domain names and
scientific selectors remain ordinary strings. Each configuration owner supplies
its own field annotations to the independent converter. External-input factories
resolve paths once without loading resources; configured runners and identity
encoding forward canonical values. Direct dataclass construction expects resolved
values. ``RhimeOutputSpec.from_params`` accepts external output options on its
own, without constructing a full run. Explicit ``save_trace`` and
``save_inversion_output`` paths remain supported alongside their Boolean switches.
