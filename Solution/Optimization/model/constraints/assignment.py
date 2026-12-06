"""Who serves which order, and how each truck's route is chained together."""
import pyomo.environ as pyo

from model.constraints.base import ConstraintBlock


class CoverageConstraints(ConstraintBlock):
    """Every order is served by exactly one dedicated truck, or tendered to the market."""

    def add(self, m, inst, cfg):
        def rule(m, i):
            served = pyo.quicksum(m.v[i, k] for k in inst.trucks_for_order[i])
            return served + m.y[i] == 1

        m.cover = pyo.Constraint(m.ORDERS, rule=rule)


class FlowConservation(ConstraintBlock):
    """If truck k serves order i, it enters i once and leaves i once.

    Entering means arriving from home (start arc) or from another order.
    Leaving means going home (end arc) or on to another order.
    """

    def add(self, m, inst, cfg):
        def inflow(m, i, k):
            terms = [m.z[j, i, k] for j in inst.predecessors.get((i, k), [])]
            if (k, i) in inst.start_set:
                terms.append(m.zs[k, i])
            return pyo.quicksum(terms) == m.v[i, k]

        def outflow(m, i, k):
            terms = [m.z[i, j, k] for j in inst.successors.get((i, k), [])]
            if (i, k) in inst.end_set:
                terms.append(m.ze[i, k])
            return pyo.quicksum(terms) == m.v[i, k]

        m.flow_in = pyo.Constraint(m.ASSIGN, rule=inflow)
        m.flow_out = pyo.Constraint(m.ASSIGN, rule=outflow)


class TruckStartEnd(ConstraintBlock):
    """A used truck starts one route from home and ends it by going home. An unused truck does neither."""

    def add(self, m, inst, cfg):
        def start_rule(m, k):
            return pyo.quicksum(m.zs[k, j] for j in inst.starts_for_truck[k]) == m.u[k]

        def end_rule(m, k):
            return pyo.quicksum(m.ze[i, k] for i in inst.ends_for_truck[k]) == m.u[k]

        m.start_once = pyo.Constraint(m.TRUCKS, rule=start_rule)
        m.end_once = pyo.Constraint(m.TRUCKS, rule=end_rule)
