"""Driver rules: deadhead share and minimum weekly earnings."""
import pyomo.environ as pyo

from model.constraints.base import ConstraintBlock
from model.expressions import earnings, empty_miles, loaded_miles


class DeadheadConstraints(ConstraintBlock):
    """Empty miles are at most `max_deadhead_share` of total miles.

    empty / (empty + loaded) <= s  is the same as  empty <= s / (1 - s) * loaded.
    """

    def add(self, m, inst, cfg):
        ratio = cfg.max_deadhead_share / (1.0 - cfg.max_deadhead_share)

        def rule(m, k):
            if not inst.orders_for_truck[k]:
                return pyo.Constraint.Skip
            return empty_miles(m, inst, k) <= ratio * loaded_miles(m, inst, k)

        m.deadhead = pyo.Constraint(m.TRUCKS, rule=rule)


class EarningsConstraints(ConstraintBlock):
    """A used truck earns at least `min_weekly_earnings`.

    ASSUMPTION: earnings = lane cost of the orders delivered. Change expressions.earnings
    if drivers are paid per mile or per load.
    """

    def add(self, m, inst, cfg):
        def rule(m, k):
            return earnings(m, inst, k) >= cfg.min_weekly_earnings * m.u[k]

        m.min_earnings = pyo.Constraint(m.TRUCKS, rule=rule)
