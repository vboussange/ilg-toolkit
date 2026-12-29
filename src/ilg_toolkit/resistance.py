"""Differentiable effective-resistance layer on conductance grid graphs using JAXScape."""

import math
from dataclasses import dataclass, replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxscape import GridGraph, GridTopology, ResistanceDistance


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _ResistanceSolverContext:
    """A resistance solver for the conductance grid graphs of one shape, with its solver state."""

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
    """Returns the resistance solver that ``solver`` selects."""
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
    """Prepares a resistance solver for conductance grid graphs of one shape."""
    if len(graph_shape) != 2 or math.prod(graph_shape) < 2:
        raise ValueError("Effective resistance requires a 2D surface with at least two vertices")
    solver = _resistance_solver(solver)
    with jax.ensure_compile_time_eval():
        topology = GridTopology(graph_shape)
        template = GridGraph(
            jnp.ones(graph_shape, dtype=jnp.float64), fun=_mean_conductance, topology=topology
        )
        state = ResistanceDistance(solver=solver).init(template)
    return _ResistanceSolverContext(topology, solver, state)


@eqx.filter_jit
def _effective_resistance(
    conductance,
    terminal_nodes,
    *,
    context: _ResistanceSolverContext,
) -> tuple[jax.Array, _ResistanceSolverContext]:
    """Computes effective resistances among vertices of a four-neighbor conductance grid graph.

    Each edge averages its two vertices' conductances. The solve runs and returns in
    float64, with zero resistance between coincident vertices.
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
    distance = ResistanceDistance(solver=context.solver)
    state = distance.reinit(graph, context.solver_state)
    resistances = distance.nodes_to_nodes_distance(graph, nodes, state=state)
    arrays, others = eqx.partition(state, eqx.is_array)
    resistances, arrays = jax.lax.optimization_barrier((resistances, arrays))
    arrays = jax.tree.map(jax.lax.stop_gradient, arrays)
    state = eqx.combine(arrays, others)
    return jnp.where(nodes[:, None] == nodes[None, :], 0, resistances), replace(
        context, solver_state=state
    )
