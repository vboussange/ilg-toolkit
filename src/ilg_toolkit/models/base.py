"""Abstract distance models deriving ecological distances from landscape features."""

import os
import warnings
from abc import abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import cast, final, overload

import coordax as cx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from numpy.typing import ArrayLike

from .._checks import _require_float64
from ..data import _validate_pairs, RegionBatch
from ..prediction import Prediction
from ..resistance import _effective_resistance, _resistance_context, _ResistanceSolverContext
from .common import _backbone, _inference_model, _pixel_to_patch_nodes


# Ordered sampling-unit pairs, or ``None`` for every distinct pair.
type _Pairs = Sequence[tuple[str, str]] | None


class AbstractDistanceModel(eqx.Module):
    """A distance model deriving ecological distances from landscape features.

    A distance model maps a region's landscape features to ecological distances
    between its sampling units. ``backbone`` computes the backbone output shared by
    every species, and ``ecological_distances`` turns the backbone output into one
    species' ecological distances for requested pairs. ``train`` estimates one set
    of parameters from every supplied region (complete pooling).

    Write a custom distance model as a final concrete subclass of one abstract
    class, and implement its abstract methods:

    - ``ConductanceModel``: ``backbone(features)`` and
      ``conductance(latent, species_index)``, returning a positive conductance surface.
    - ``EmbeddingDistanceModel``: ``backbone(features)`` and
      ``embedding(latent, species_index)``, returning a grid with the embedding
      dimension last.
    - ``AbstractDistanceModel``: ``backbone(features)`` and
      ``ecological_distances(latent, pairs, species_index)``, returning ecological
      distances aligned with ``pairs``.

    Declare static ``species`` and ``patch_size`` fields; conductance models
    also declare a static ``solver`` holding their resistance solver.
    ``species`` is a tuple of unique species names, one per species-specific head
    in parameter order, or ``None`` for one unnamed species.
    Keep fields and initialization together in the concrete class, and compose
    existing concrete models to reuse their behavior instead of subclassing them.

    Landscape features have shape ``(rows, columns, features)``, with meanings and
    order shared by every region. Grid positions are integer ``(row, column)``
    cells, each mapped to the vertex of its containing patch. Training,
    calibration fitting, prediction and conductance surfaces raise a
    ``ValueError`` naming the trim needed when ``patch_size`` does not divide a
    raster's rows and columns, and warn, naming them, about sampling units of one
    species that share a vertex. During training, ``species_index`` may be a
    scalar integer array, so select species parameters by array indexing. The
    inherited ``predict`` returns ecological distances for a ``query``, and
    ``train`` estimates the array-valued parameters with the chosen loss. See the
    experimental [multispecies example](../examples/multispecies.md) for species
    labels.

    Calibration fitting, prediction, validation and conductance surfaces evaluate
    the model in Equinox inference mode (``eqx.nn.inference_mode``). Training clears
    every ``inference`` flag and binds its own random key to each
    inference-dependent layer whose call accepts ``key``, such as
    ``eqx.nn.Dropout``; the bound key applies when the caller passes no key or
    ``None``, as ``eqx.nn.Sequential`` does. A bound key draws one dropout mask per
    layer and update: repeated calls of the layer, and calls mapped over patches or
    pixels with ``jax.vmap``, share it, so apply dropout to the whole grid for
    independent masks. Stateful layers (Equinox state indices, such as
    ``eqx.nn.BatchNorm``) raise a ``TypeError``.

    Examples:
        A single-species embedding-distance model with a trainable linear feature map:

        >>> @final
        ... class LinearEmbedding(EmbeddingDistanceModel):
        ...     weights: jax.Array
        ...     species: tuple[str, ...] | None = eqx.field(static=True, default=None)
        ...     patch_size: int = eqx.field(static=True, default=1)
        ...
        ...     def backbone(self, features: jax.Array) -> jax.Array:
        ...         return features @ self.weights
        ...
        ...     def embedding(self, latent: jax.Array, species_index) -> jax.Array:
        ...         return latent
        >>> distance_model = LinearEmbedding(jnp.eye(2))
    """

    species: eqx.AbstractVar[tuple[str, ...] | None]
    patch_size: eqx.AbstractVar[int]

    def __check_init__(self):
        if self.species is not None and not isinstance(self.species, tuple):
            raise ValueError("Distance-model species must be a tuple of names or None")
        _species_names(self.species)

    @abstractmethod
    def backbone(self, features: jax.Array) -> jax.Array:
        """Computes the backbone output, shared by every species, from landscape features.

        Args:
            features: Landscape features with shape ``(rows, columns, features)``.

        Returns:
            The backbone output, with one leading row and column per vertex and
            output channels last.
        """

    @abstractmethod
    def ecological_distances(
        self,
        latent: jax.Array,
        pairs: tuple[jax.Array, tuple[jax.Array, jax.Array]],
        species_index: int | jax.Array,
    ) -> jax.Array:
        """Computes one species' ecological distances for pairs of sampling units.

        Args:
            latent: Backbone output of the region.
            pairs: ``(vertices, (left, right))``: ``vertices`` locates sampling
                units on the flattened, row-major vertex grid, and ``left`` and
                ``right`` index those sampling units, one array for each end of a
                pair.
            species_index: Parameter row of the species, an integer or a scalar
                integer array.

        Returns:
            Non-negative ecological distances aligned with ``left`` and ``right``.
        """

    @overload
    def predict(
        self, region: RegionBatch, query: Mapping[str, Sequence[tuple[str, str]] | None]
    ) -> dict[str, Prediction]: ...

    @overload
    def predict(
        self, region: RegionBatch, query: Sequence[tuple[str, str]] | None = None
    ) -> Prediction: ...

    def predict(
        self,
        region: RegionBatch,
        query: Mapping[str, Sequence[tuple[str, str]] | None]
        | Sequence[tuple[str, str]]
        | None = None,
    ) -> Prediction | dict[str, Prediction]:
        """Predicts ecological distances for the queried species and sampling-unit pairs.

        The backbone output is computed once for every queried species, and each
        species' ecological distances once between every pair of its sampling
        units; a pair and its reversal read the same distance. Explicit pairs limit
        the returned values and the pair labels generated, and every pair selection
        on regions of the same shape reuses the same compiled programs.
        ``as_matrix()`` on a result allocates a square array over sampling units.

        Args:
            region: Region batch holding the landscape features and sampling units.
            query: A mapping from species names of the distance model's
                ``species`` to ordered sampling-unit pairs, or to ``None`` for every
                distinct pair in sampling-unit order. A single-species model also
                accepts a sequence of pairs, or ``None`` (default) for every
                distinct pair.

        Returns:
            A mapping of ecological distances by species in query order for a
            mapping query, or one ``Prediction`` otherwise.

        Raises:
            ValueError: If a species is unknown, a multispecies model receives a
                sequence or ``None``, the query pairs are empty or repeat a pair,
                or a pair names an unknown sampling unit.
            RuntimeError: If float64 is disabled.
        """
        _require_float64()
        requests, by_species = _resolve_query(self.species, query)
        results = {
            name: Prediction(values, labels, region.name, prepared.sampling_unit_ids, name)
            for name, (prepared, labels, values) in _species_distances(
                self, region, requests
            ).items()
        }
        return _query_results(results, by_species)


class ConductanceModel(AbstractDistanceModel):
    """A patch encoder whose conductance surface weights a conductance grid graph.

    Each patch is one vertex with a positive conductance, and each edge between
    neighboring vertices averages their conductances. The effective-resistance
    layer returns the effective resistance between sampling-unit vertices as
    ecological distance. Custom patch encoders implement ``backbone`` and
    ``conductance`` and declare a static ``solver`` alongside their other fields: the
    resistance solver, a Lineax solver that ``jaxscape.ResistanceDistance(solver=...)``
    accepts, or ``None`` for JAXScape's default solver, ``ResistanceDistance().solver``.
    The field is static: the solver must hold no JAX arrays.
    """

    solver: eqx.AbstractVar[lx.AbstractLinearSolver | None]

    @abstractmethod
    def conductance(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Computes one species' positive conductance surface from the backbone output.

        Args:
            latent: Backbone output of the region.
            species_index: Parameter row of the species, an integer or a scalar
                integer array.

        Returns:
            Positive conductances with shape ``(rows // patch_size,
            columns // patch_size)``, one per vertex.
        """

    def screening(self, species_index: int | jax.Array) -> jax.Array | None:
        """Returns one species' Laplacian screening parameter ``gamma > 0``, or ``None`` if unscreened."""
        del species_index
        return None

    def ecological_distances(
        self,
        latent: jax.Array,
        pairs: tuple[jax.Array, tuple[jax.Array, jax.Array]],
        species_index: int | jax.Array,
    ) -> jax.Array:
        """Computes float64 effective resistances for pairs of sampling units.

        Each call prepares its own resistance solver.

        Args:
            latent: Backbone output of the region.
            pairs: ``(vertices, (left, right))``, as in
                ``AbstractDistanceModel.ecological_distances``.
            species_index: Parameter row of the species, an integer or a scalar
                integer array.

        Returns:
            Effective resistances aligned with ``left`` and ``right``.
        """
        return _resistance_distances(self, latent, pairs, species_index, context=None)[0]

    def conductance_surface(self, region: RegionBatch, species: str | None = None) -> cx.Field:
        """Returns one species' positive conductance surface over a region.

        The surface has one value per vertex along ``row`` and ``column``
        dimensions. When the region's landscape features carry numeric row and
        column coordinates, as ``cx.from_xarray`` keeps them, each vertex is
        labeled with the center of its patch: the mean coordinate of its cells.
        Otherwise the dimensions carry no coordinates. Sampling units sharing a
        vertex trigger a ``UserWarning`` naming them.

        Args:
            region: Region batch whose raster rows and columns are multiples of
                ``patch_size``.
            species: A name from the distance model's ``species``; ``None``
                (default) selects the species of a single-species model.

        Returns:
            The conductance surface as a ``coordax.Field`` with ``row`` and
            ``column`` dimensions.

        Raises:
            ValueError: If the species is unknown or missing for a multispecies
                model, or ``patch_size`` does not divide the raster.
            RuntimeError: If float64 is disabled.

        Examples:
            Write a learned surface as a GeoTIFF with rioxarray, reattaching the
            coordinate reference system of the raster the features came from:

                surface = distance_model.conductance_surface(region).to_xarray()
                surface = surface.rename(row="y", column="x").rio.write_crs(raster.rio.crs)
                surface.rio.to_raster("conductance.tif")
        """
        _require_float64()
        index = _species_index(self.species, species)
        _check_regions(self, (region,))
        model = _inference_model(self)
        surface = _checked_conductance(model, _backbone(model, region.feature_array, None), index)
        return cx.field(
            surface,
            _patch_axis(region.features.axes.get("row"), "row", self.patch_size),
            _patch_axis(region.features.axes.get("column"), "column", self.patch_size),
        )


class EmbeddingDistanceModel(AbstractDistanceModel):
    """A distance model deriving squared embedding distances from landscape features.

    Custom embedding-distance models implement ``backbone`` and ``embedding``.
    """

    @abstractmethod
    def embedding(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Computes one species' embedding of every vertex from the backbone output.

        Args:
            latent: Backbone output of the region.
            species_index: Parameter row of the species, an integer or a scalar
                integer array.

        Returns:
            Embeddings with shape ``(rows // patch_size, columns // patch_size,
            embedding dimension)``.
        """

    def ecological_distances(
        self,
        latent: jax.Array,
        pairs: tuple[jax.Array, tuple[jax.Array, jax.Array]],
        species_index: int | jax.Array,
    ) -> jax.Array:
        """Computes squared embedding distances for pairs of sampling units.

        Args:
            latent: Backbone output of the region.
            pairs: ``(vertices, (left, right))``, as in
                ``AbstractDistanceModel.ecological_distances``.
            species_index: Parameter row of the species, an integer or a scalar
                integer array.

        Returns:
            Squared Euclidean distances between the embeddings of the vertices of
            ``left`` and ``right``.
        """
        nodes, (left, right) = pairs
        grid = self.embedding(latent, species_index)
        embeddings = grid.reshape(-1, grid.shape[-1])[nodes]
        return jnp.sum(jnp.square(embeddings[left] - embeddings[right]), axis=-1)


def _species_names(species: Sequence[str] | None) -> tuple[str, ...] | None:
    """Validates species names and returns them as a tuple, or ``None`` for one unnamed species."""
    if species is None:
        return None
    if isinstance(species, (str, bytes)) or not isinstance(species, Sequence):
        raise ValueError("Species must be a sequence of names or None")
    names = tuple(species)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Species must contain at least one nonempty name")
    if len(set(names)) != len(names):
        raise ValueError(f"Species names must be unique, got {names!r}")
    return names


def _species_rows(species: tuple[str, ...] | None) -> int:
    """Returns the number of species-specific parameter rows: one per name, or one unnamed."""
    return 1 if species is None else len(species)


def _patch_axis(axis: cx.Coordinate | None, dimension: str, patch_size: int) -> cx.Coordinate | str:
    """Returns patch-center coordinates along one raster dimension, or the dimension name.

    Each patch center is the mean coordinate of its ``patch_size`` cells, for
    increasing and decreasing coordinates alike.
    """
    if not isinstance(axis, cx.LabeledAxis) or not np.issubdtype(axis.ticks.dtype, np.number):
        return dimension
    centers = axis.ticks.astype(np.float64).reshape(-1, patch_size).mean(axis=1)
    return cx.LabeledAxis(dimension, centers)


def _plural(count: int, noun: str) -> str:
    """Formats a count with its noun, pluralized with an ``s``."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _patch_trim(region: RegionBatch, patch_size: int) -> str | None:
    """Describes how to trim a region's raster to whole patches, or returns ``None``."""
    height, width = region.features.shape[:2]
    rows, columns = height % patch_size, width % patch_size
    if not rows and not columns:
        return None
    if height < patch_size or width < patch_size:
        return (
            f"Region {region.name!r} ({height} x {width} cells) is smaller than one "
            f"{patch_size} x {patch_size} patch"
        )
    drop = " and ".join(
        _plural(count, noun) for count, noun in ((rows, "row"), (columns, "column")) if count
    )
    return (
        f"Region {region.name!r} ({height} x {width} cells): drop {drop} "
        f"to get {height - rows} x {width - columns} cells"
    )


def _shared_vertices(region: RegionBatch, patch_size: int) -> str | None:
    """Names the sampling units of one species sharing a vertex in a region, or returns ``None``."""
    positions = np.asarray(region.grid_positions) // patch_size
    species = (None,) * len(positions) if region.species is None else region.species
    groups: dict[tuple[str | None, int, int], list[str]] = {}
    for name, label, (row, column) in zip(
        species, region.sampling_unit_ids, positions.tolist(), strict=True
    ):
        groups.setdefault((name, row, column), []).append(label)
    shared = [
        ("" if name is None else f"{name} ") + f"({', '.join(labels)})"
        for (name, _, _), labels in groups.items()
        if len(labels) > 1
    ]
    return f"region {region.name!r}: {', '.join(shared)}" if shared else None


# Directories skipped when attributing warnings: the toolkit, and the Equinox and
# JAX wrappers around its methods, so that a warning points at the caller's code.
_INTERNAL_FILES = tuple(
    os.path.dirname(path)
    for path in (os.path.dirname(__file__), eqx.__file__, jax.__file__)
    if path
)


def _check_regions(model: AbstractDistanceModel, regions: Iterable[RegionBatch]) -> None:
    """Checks region batches where a distance model first receives them.

    Raises a ``ValueError`` naming the trim each raster needs when ``patch_size``
    does not divide its rows and columns, and emits one ``UserWarning`` naming
    the sampling units of each species that share a vertex.
    """
    regions = tuple({id(region): region for region in regions}.values())
    patch_size = model.patch_size
    trims = dict.fromkeys(trim for region in regions if (trim := _patch_trim(region, patch_size)))
    if trims:
        raise ValueError(
            f"Raster rows and columns must be multiples of the distance model's "
            f"patch_size={patch_size}. " + "; ".join(trims)
        )
    shared = dict.fromkeys(
        found for region in regions if (found := _shared_vertices(region, patch_size))
    )
    if shared:
        warnings.warn(
            f"Sampling units share a vertex at patch_size={patch_size}: " + "; ".join(shared),
            UserWarning,
            skip_file_prefixes=_INTERNAL_FILES,
        )


def _model_species(model: AbstractDistanceModel) -> tuple[str | None, ...]:
    """Returns the species names in parameter order; ``None`` names one unnamed species."""
    return (None,) if model.species is None else model.species


@final
@dataclass(frozen=True)
class _SpeciesQuery:
    """One queried species: its name, parameter row, and pairs (``None`` for every pair)."""

    name: str | None
    index: int
    pairs: tuple[tuple[str, str], ...] | None


def _species_index(species: tuple[str, ...] | None, name: str | None) -> int:
    """Returns the parameter row of a named species, or of a single-species model's species."""
    if name is None:
        if species is not None and len(species) > 1:
            raise ValueError(f"Multispecies models require a species name from {species!r}")
        return 0
    if species is None or name not in species:
        raise ValueError(f"Unknown species {name!r}; the distance model's species are {species!r}")
    return species.index(name)


def _query_pairs_or_all(pairs: object) -> tuple[tuple[str, str], ...] | None:
    """Returns one species' query pairs as a tuple, or ``None`` for every distinct pair."""
    if pairs is None:
        return None
    if isinstance(pairs, np.ndarray):
        pairs = [tuple(pair) for pair in pairs.tolist()] if pairs.ndim == 2 else pairs.tolist()
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence):
        raise ValueError("Query pairs must be a sequence of sampling-unit pairs or None")
    return tuple(cast(Sequence[tuple[str, str]], pairs))


def _resolve_query(
    species: tuple[str, ...] | None, query: Mapping[str, _Pairs] | _Pairs
) -> tuple[tuple[_SpeciesQuery, ...], bool]:
    """Returns the queried species in query order, and whether results are keyed by species.

    A mapping names species from ``species`` and returns results by species. A
    sequence of pairs, or ``None``, queries the only species of a single-species
    model and returns one result.
    """
    if isinstance(query, Mapping):
        if not query:
            raise ValueError("A species query must name at least one species")
        requests = []
        for name, pairs in query.items():
            if not isinstance(name, str):
                raise ValueError(f"Query species must be names, got {name!r}")
            requests.append(
                _SpeciesQuery(name, _species_index(species, name), _query_pairs_or_all(pairs))
            )
        return tuple(requests), True
    if species is not None and len(species) != 1:
        raise ValueError(
            "Multispecies models require a query mapping species names to pairs, "
            f"with species from {species!r}"
        )
    name = None if species is None else species[0]
    return (_SpeciesQuery(name, 0, _query_pairs_or_all(query)),), False


def _query_results[T](results: Mapping[str | None, T], by_species: bool) -> T | dict[str, T]:
    """Returns results by species for a species query, or the single result otherwise."""
    if by_species:
        return cast(dict[str, T], dict(results))
    (result,) = results.values()
    return result


def _query_regions(
    species: tuple[str | None, ...], region: RegionBatch, requests: tuple[_SpeciesQuery, ...]
) -> dict[str | None, RegionBatch]:
    """Returns the region batch of each queried species' sampling units.

    ``species`` are the distance model's species in parameter order.
    """
    if len(species) > 1 and region.species is None:
        raise ValueError("Multispecies queries require sampling-unit species labels")
    if species == (None,) and region.species is not None:
        raise ValueError(
            "Named observations or sampling units require a distance model with species"
        )
    return {request.name: _region_for_species(region, request.name) for request in requests}


def _check_query(
    species: tuple[str | None, ...], region: RegionBatch, requests: tuple[_SpeciesQuery, ...]
) -> None:
    """Raises a ``ValueError`` if a query's species or pairs do not fit a region batch."""
    regions = _query_regions(species, region, requests)
    for request in requests:
        _query_pairs(regions[request.name], request.pairs)


def _region_for_species(region: RegionBatch, name: str | None) -> RegionBatch:
    """Returns the region batch of one species' sampling units."""
    if region.species is None:
        return region
    indices = tuple(index for index, species in enumerate(region.species) if species == name)
    if len(indices) < 2:
        raise ValueError("A species query requires at least two sampling units in the region")
    # The region batch is concrete; an enclosing compilation keeps it as a constant.
    with jax.ensure_compile_time_eval():
        return replace(
            region,
            sampling_unit_ids=tuple(region.sampling_unit_ids[index] for index in indices),
            grid_positions=jnp.asarray(region.grid_positions)[jnp.asarray(indices)],
            species=None,
        )


def _query_pairs(
    region: RegionBatch, pairs: Sequence[tuple[str, str]] | None
) -> tuple[tuple[tuple[str, str], ...], tuple[jax.Array, jax.Array]]:
    """Returns validated query pair labels and their sampling-unit indices in a region."""
    raw = tuple(combinations(region.sampling_unit_ids, 2)) if pairs is None else tuple(pairs)
    if not raw:
        raise ValueError("A query requires at least one sampling-unit pair")
    labels = _validate_pairs(raw)
    lookup = {label: index for index, label in enumerate(region.sampling_unit_ids)}
    unknown = dict.fromkeys(label for pair in labels for label in pair if label not in lookup)
    if unknown:
        raise ValueError(
            f"Query pairs name sampling units absent from region {region.name!r}: "
            + ", ".join(unknown)
        )
    indices = np.asarray([(lookup[a], lookup[b]) for a, b in labels], dtype=np.int32)
    return labels, (jnp.asarray(indices[:, 0]), jnp.asarray(indices[:, 1]))


def _species_distances(
    model: AbstractDistanceModel,
    region: RegionBatch,
    requests: tuple[_SpeciesQuery, ...],
    extra_pairs: Mapping[str | None, tuple[tuple[str, str], ...]] | None = None,
) -> dict[str | None, tuple[RegionBatch, tuple[tuple[str, str], ...], jax.Array]]:
    """Computes each queried species' region batch, pair labels and ecological distances.

    The backbone output and the resistance solver are prepared once, in inference
    mode, and the queried species share the solver state. ``extra_pairs`` appends a
    species' additional pairs after its explicit query pairs, in both the labels and
    the distances.
    """
    regions = _query_regions(_model_species(model), region, requests)
    _check_regions(model, (region,))
    model = _inference_model(model)
    context = _prepare_distance_context(model, region.feature_array)
    latent = _backbone(model, region.feature_array, None)
    results = {}
    for request in requests:
        prepared = regions[request.name]
        extra = () if extra_pairs is None else extra_pairs.get(request.name, ())
        pairs = request.pairs
        if extra:
            assert pairs is not None
            pairs = (*pairs, *extra)
        labels, values, context = _query_distances_from_latent(
            model, latent, prepared, pairs, species_index=request.index, context=context
        )
        results[request.name] = (prepared, labels, values)
    return results


def _prepare_distance_context(
    model: AbstractDistanceModel, features: ArrayLike
) -> _ResistanceSolverContext | None:
    """Prepares a resistance solver for a region's conductance grid graph.

    Distance models without a conductance grid graph need no solver.
    """
    if not isinstance(model, ConductanceModel):
        return None
    shape = jnp.asarray(features).shape
    if len(shape) != 3 or shape[0] % model.patch_size or shape[1] % model.patch_size:
        raise ValueError("Raster dimensions must be divisible by model patch_size")
    graph_shape = (shape[0] // model.patch_size, shape[1] // model.patch_size)
    return _resistance_context(graph_shape, model.solver)


def _resistance_distances(
    model: ConductanceModel,
    latent: jax.Array,
    pairs: tuple[jax.Array, tuple[jax.Array, jax.Array]],
    species_index: int | jax.Array,
    *,
    context: _ResistanceSolverContext | None,
) -> tuple[jax.Array, _ResistanceSolverContext]:
    """Computes a patch encoder's effective resistances with a prepared or new solver.

    Returns the effective resistances aligned with the pairs and the context for the
    next solve.
    """
    nodes, indices = pairs
    surface = model.conductance(latent, species_index)
    if context is None:
        context = _resistance_context(surface.shape, model.solver)
    resistances, context = _effective_resistance(
        surface, nodes, context=context, screening=model.screening(species_index)
    )
    return resistances[indices], context


def _query_distances_from_latent(
    model: AbstractDistanceModel,
    latent: jax.Array,
    region: RegionBatch,
    pairs: Sequence[tuple[str, str]] | None,
    *,
    species_index: int | jax.Array,
    context: _ResistanceSolverContext | None,
) -> tuple[tuple[tuple[str, str], ...], jax.Array, _ResistanceSolverContext | None]:
    """Returns query pair labels, checked ecological distances and the next solve's context.

    One compiled program computes the ecological distances between every pair of
    the region's sampling units; pair selections on regions of the same shape
    reuse it.
    """
    labels, (left, right) = _query_pairs(region, pairs)
    raster_shape = (region.feature_array.shape[0], region.feature_array.shape[1])
    matrix, context = _distance_matrix(
        model, latent, region.pixel_nodes, raster_shape, species_index, context
    )
    return labels, _pair_distances(matrix, left, right), context


@eqx.filter_jit
def _distance_matrix(
    model: AbstractDistanceModel,
    latent: jax.Array,
    pixel_nodes: jax.Array,
    raster_shape: tuple[int, int],
    species_index: int | jax.Array,
    context: _ResistanceSolverContext | None,
) -> tuple[jax.Array, _ResistanceSolverContext | None]:
    """Computes one species' symmetric matrix of ecological distances between sampling units.

    Returns the matrix and the context for the next solve.
    """
    count = pixel_nodes.shape[0]
    left, right = np.triu_indices(count, 1)
    values, context = _distances_from_latent(
        model,
        latent,
        pixel_nodes,
        (jnp.asarray(left), jnp.asarray(right)),
        raster_shape=raster_shape,
        species_index=species_index,
        context=context,
    )
    matrix = jnp.zeros((count, count), values.dtype).at[left, right].set(values)
    return matrix + matrix.T, context


@eqx.filter_jit
def _pair_distances(matrix: jax.Array, left: jax.Array, right: jax.Array) -> jax.Array:
    """Returns the checked ecological distances of pairs of sampling units from their matrix."""
    values = matrix[left, right]
    return eqx.error_if(
        values,
        jnp.any(~jnp.isfinite(values) | (values < 0)),
        "Distance model produced nonfinite or negative ecological distances",
    )


@eqx.filter_jit
def _checked_conductance(
    model: ConductanceModel, latent: jax.Array, species_index: int
) -> jax.Array:
    """Computes one species' conductance surface, checked to be finite and positive."""
    surface = model.conductance(latent, species_index)
    return eqx.error_if(
        surface,
        jnp.any(~jnp.isfinite(surface) | (surface <= 0)),
        "Distance model produced nonfinite or nonpositive conductance",
    )


def _distances_from_latent(
    model: AbstractDistanceModel,
    latent: jax.Array,
    pixel_nodes: jax.Array,
    indices: tuple[jax.Array, jax.Array],
    *,
    raster_shape: tuple[int, int],
    species_index: int | jax.Array = 0,
    context: _ResistanceSolverContext | None = None,
) -> tuple[jax.Array, _ResistanceSolverContext | None]:
    """Computes one species' ecological distances from the backbone output.

    Returns the ecological distances and the context for the next solve, which is
    ``context`` for a distance model that computes its own.
    """
    nodes = _pixel_to_patch_nodes(
        pixel_nodes,
        raster_shape=raster_shape,
        patch_size=model.patch_size,
    )
    pairs = (nodes, indices)
    if isinstance(model, ConductanceModel):
        return _resistance_distances(model, latent, pairs, species_index, context=context)
    return model.ecological_distances(latent, pairs, species_index), context
