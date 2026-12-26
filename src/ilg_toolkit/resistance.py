"""Differentiable effective-resistance layer on conductance grid graphs using JAXScape."""

import math
from dataclasses import dataclass, replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jax.experimental.sparse import BCOO
from jaxscape import GridGraph, GridTopology, ResistanceDistance
from jaxscape.resistance_distance import (
    _laplacian_data_pullback,
    _unit_columns,
    _values,
)
from jaxscape.solvers.operator import _batched_linear_solve_impl, _solver_state
from jaxscape.utils import _matmul, bcoo_diag


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _ResistanceSolverContext:
    """A resistance solver for the conductance grid graphs of one shape, with its solver state.

    Attributes:
        topology: The edges of the conductance grid graphs the context solves, built
            once for their shape, so that each solve computes only the edge weights.
        solver: The resistance solver, a Lineax solver that JAXScape's
            ``ResistanceDistance`` accepts.
        solver_state: The solver state of the latest solve, which the next solve
            reinitializes: a pytree whose leaves may be arrays or other Python objects.
    """

    topology: GridTopology
    solver: lx.AbstractLinearSolver
    solver_state: Any

    @property
    def graph_shape(self) -> tuple[int, int]:
        """Shape of the conductance grid graphs the context solves."""
        return self.topology.shape


def _mean_conductance(left, right):
    """Returns the conductance of an edge: the mean of its two vertices' conductances."""
    return 0.5 * (left + right)


def _resistance_solver(solver: lx.AbstractLinearSolver | None) -> lx.AbstractLinearSolver:
    """Returns the resistance solver that ``solver`` selects.

    Args:
        solver: A Lineax solver that JAXScape's ``ResistanceDistance`` accepts, or
            ``None`` for the default solver of ``ResistanceDistance``.

    Returns:
        ``solver``, or JAXScape's default solver for ``None``.

    Raises:
        TypeError: If ``solver`` is neither ``None`` nor a Lineax solver.
    """
    resolved = ResistanceDistance().solver if solver is None else solver
    if not isinstance(resolved, lx.AbstractLinearSolver):
        raise TypeError(
            "solver must be a Lineax solver that jaxscape.ResistanceDistance accepts, or None "
            f"for JAXScape's default solver; got {type(solver).__name__}"
        )
    return resolved


def _resistance_context(
    graph_shape: tuple[int, ...], solver: lx.AbstractLinearSolver | None
) -> _ResistanceSolverContext:
    """Prepares a resistance solver for conductance grid graphs of one shape.

    The context holds the edges of the grid graphs of its shape and the solver state
    that ``ResistanceDistance.init`` prepares on a uniform conductance grid graph.
    Preparation runs eagerly, also inside traced functions.

    Args:
        graph_shape: Shape of the conductance grid graphs, ``(rows, columns)``.
        solver: The resistance solver, a Lineax solver that JAXScape's
            ``ResistanceDistance`` accepts, or ``None`` for its default solver.

    Returns:
        The context to pass to ``_effective_resistance``.

    Raises:
        ValueError: If ``graph_shape`` is not a 2D shape with at least two vertices.
        TypeError: If ``solver`` is neither ``None`` nor a Lineax solver.
    """
    if len(graph_shape) != 2 or math.prod(graph_shape) < 2:
        raise ValueError("Effective resistance requires a 2D surface with at least two vertices")
    solver = _resistance_solver(solver)
    # Some solvers factorize or build a hierarchy on the host in `init`, and a state built
    # inside a trace can lose what later solves reuse, so the state is built from concrete
    # arrays, also inside a trace.
    with jax.ensure_compile_time_eval():
        topology = GridTopology(graph_shape)
        template = GridGraph(
            jnp.ones(graph_shape, dtype=jnp.float64), fun=_mean_conductance, topology=topology
        )
        state = ResistanceDistance(solver=solver).init(template)
    return _ResistanceSolverContext(topology, solver, state)


@eqx.filter_custom_vjp
def _screened_selected_inverse(
    data_and_gamma: tuple[jax.Array, jax.Array],
    indices: jax.Array,
    shape: tuple[int, ...],
    nodes: jax.Array,
    solver: lx.AbstractLinearSolver,
    state: Any,
) -> jax.Array:
    """Returns selected rows and columns of ``(L + gamma * I)^-1`` for ``nodes``."""
    return _screened_selected_inverse_fwd(
        None, data_and_gamma, indices, shape, nodes, solver, state
    )[0]


def _screened_selected_inverse_fwd(
    perturbed, data_and_gamma, indices, shape, nodes, solver, state
):
    del perturbed
    data, gamma = data_and_gamma
    n = shape[0]
    degree = jax.ops.segment_sum(data, indices[:, 0], num_segments=n)
    matrix = bcoo_diag(degree + gamma, indices.dtype) - BCOO((data, indices), shape=shape)
    solve_state = _solver_state(matrix, solver, None, state)
    basis = _unit_columns(nodes, n, matrix.dtype)
    m = basis.shape[1]
    rhs = jnp.pad(basis, ((0, 0), (0, -m % 8)))
    potentials = _batched_linear_solve_impl(
        matrix, rhs, solver, state=solve_state, options=None
    )[:, :m]
    return _values(potentials, nodes), potentials


_screened_selected_inverse.def_fwd(_screened_selected_inverse_fwd)


@_screened_selected_inverse.def_bwd
def _screened_selected_inverse_bwd(
    potentials, cotangent, perturbed, data_and_gamma, indices, shape, nodes, solver, state
):
    del data_and_gamma, nodes, solver, state
    if cotangent is None:
        return (None, None)
    data_perturbed, gamma_perturbed = (True, True) if perturbed is None else perturbed
    if not data_perturbed and not gamma_perturbed:
        return (None, None)
    adjoint = _matmul(potentials, cotangent)
    grad_data = (
        _laplacian_data_pullback(adjoint, potentials, indices, shape)
        if data_perturbed
        else None
    )
    grad_gamma = -jnp.sum(adjoint * potentials) if gamma_perturbed else None
    return (grad_data, grad_gamma)


@eqx.filter_jit
def _effective_resistance(
    conductance,
    terminal_nodes,
    *,
    context: _ResistanceSolverContext,
    screening: jax.Array | float | None = None,
) -> tuple[jax.Array, _ResistanceSolverContext]:
    """Computes effective resistances among vertices of a conductance grid graph.

    Each edge of the four-neighbor grid graph averages its two vertices'
    conductances. When ``screening`` (``gamma > 0``) is provided, the solve uses
    the screened (uniformly grounded) Laplacian ``L + gamma * I`` instead of the
    single-vertex grounded Laplacian. The solve runs and returns in float64, with
    zero resistance between coincident vertices. Invalid inputs and failed solves
    raise errors.

    The returned context holds the solver state reinitialized for ``conductance``.
    Passing it to the next call lets the solver reuse what it prepared; passing an
    earlier state stays correct.

    Args:
        conductance: Positive conductance surface with shape ``(rows, columns)``.
        terminal_nodes: Row-major vertex indices of the sampling units.
        context: Resistance solver prepared for the surface's shape.
        screening: Optional positive screening parameter ``gamma`` for ``L + gamma * I``.

    Returns:
        The float64 square matrix of effective resistances among ``terminal_nodes``,
        and the context for the next solve.
    """
    surface = jnp.asarray(conductance)
    if surface.ndim != 2 or surface.size < 2:
        raise ValueError("conductance must be a 2D surface with at least two graph vertices")
    if not jnp.issubdtype(surface.dtype, jnp.floating):
        raise TypeError("conductance must have a real floating dtype")
    surface = eqx.error_if(
        surface,
        jnp.any(~jnp.isfinite(surface) | (surface <= 0)),
        "conductance must be finite and strictly positive",
    )
    nodes = jnp.asarray(terminal_nodes)
    if nodes.ndim != 1 or nodes.size == 0 or not jnp.issubdtype(nodes.dtype, jnp.integer):
        raise ValueError("terminal_nodes must be a nonempty one-dimensional integer array")
    nodes = eqx.error_if(
        nodes,
        jnp.any((nodes < 0) | (nodes >= surface.size)),
        "terminal_nodes fall outside the conductance grid",
    ).astype(jnp.int32)
    if context.graph_shape != surface.shape:
        raise ValueError(
            f"Solver context shape {context.graph_shape} does not match surface {surface.shape}"
        )
    graph = GridGraph(surface.astype(jnp.float64), fun=_mean_conductance, topology=context.topology)
    if screening is None:
        distance = ResistanceDistance(solver=context.solver)
        state = distance.reinit(graph, context.solver_state)
        resistances = distance.nodes_to_nodes_distance(graph, nodes, state=state)
    else:
        gamma = jnp.asarray(screening, dtype=jnp.float64)
        gamma = eqx.error_if(
            gamma,
            ~jnp.isfinite(gamma) | (gamma <= 0),
            "screening must be finite and strictly positive",
        )
        A = graph.get_adjacency_matrix()
        degree = jax.ops.segment_sum(A.data, A.indices[:, 0], num_segments=A.shape[0])
        matrix = bcoo_diag(degree + gamma, A.indices.dtype) - A
        state = _solver_state(matrix, context.solver, None, context.solver_state)
        selected_inverse = _screened_selected_inverse(
            (A.data, gamma),
            A.indices,
            A.shape,
            nodes.astype(A.indices.dtype),
            context.solver,
            state,
        )
        diagonal = jnp.diag(selected_inverse)
        resistances = diagonal[:, None] + diagonal[None, :] - selected_inverse - selected_inverse.T
    # Solver calls with side effects, such as cuDSS's, run unordered, and the next
    # reinitialization can replace what this state holds, so its arrays wait for these
    # solves. The barrier takes only arrays; the state's other leaves pass around it.
    # Under jax==0.10, coupling differentiated `resistances` with `arrays` in one
    # `optimization_barrier` lifts `arrays` to a JVPTracer; strip it so carried
    # solver states never carry tangents into custom_vjp / FFI calls.
    arrays, others = eqx.partition(state, eqx.is_array)
    resistances, arrays = jax.lax.optimization_barrier((resistances, arrays))
    arrays = jax.tree.map(jax.lax.stop_gradient, arrays)
    state = eqx.combine(arrays, others)
    return jnp.where(nodes[:, None] == nodes[None, :], 0, resistances), replace(
        context, solver_state=state
    )
