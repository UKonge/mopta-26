"""Delivery times, delivery windows, subtour elimination and the return home."""
import pyomo.environ as pyo

from model.constraints.base import ConstraintBlock


class TimingConstraints(ConstraintBlock):
    """Delivery times follow the route order.

    Windows are enforced by the bounds on m.T. Because every leg takes positive time,
    these constraints also rule out loops that never connect to home, so no separate
    subtour elimination is needed.

    The first-leg constraint anchors each truck's route to its departure time D[k]:
    if truck k starts with order j, the delivery time T[j] must be at least
    D[k] + (travel time from k's home to j).
    """

    def add(self, m, inst, cfg):
        def precedence(m, i, j, k):
            delta = inst.travel_days(i, j)
            big_m = max(0.0, float(inst.t_max[i]) + delta - float(inst.t_min[j]))
            return m.T[j] - m.T[i] >= delta - big_m * (1 - m.z[i, j, k])

        def first_leg(m, k, j):
            delta = inst.first_leg_days(k, j)
            # M must exceed max(D[k] + delta - T[j]) when zs[k,j] = 0, i.e. M >= D_max + delta.
            big_m = float(inst.t_max.max()) + delta
            return m.T[j] >= m.D[k] + delta - big_m * (1 - m.zs[k, j])

        m.precedence = pyo.Constraint(m.ARCS, rule=precedence)
        m.first_leg = pyo.Constraint(m.STARTS, rule=first_leg)


class HomeReturnConstraints(ConstraintBlock):
    """Truck k is back home within `home_by_day` days of its departure D[k].

    The constraint T[i] + return_days(i,k) <= D[k] + home_by_day links the
    final delivery time to the departure variable so the 5-day rule is
    relative to when the truck left home, not to any fixed epoch.

    The rule that the final load is within the home radius is applied when the
    end arcs are created (see build_week_instance / build_full_instance), so
    only near-home orders can end a route.
    """

    def add(self, m, inst, cfg):
        def rule(m, i, k):
            back = inst.return_days(i, k)
            # M must exceed max(T[i] + back - D[k] - home_by) when ze[i,k] = 0.
            big_m = float(inst.t_max[i]) + back
            return m.T[i] + back <= m.D[k] + cfg.home_by_day + big_m * (1 - m.ze[i, k])

        m.home_return = pyo.Constraint(m.ENDS, rule=rule)
