import pyomo.environ as pyo

from model.expressions import empty_miles, loaded_miles


def add_objective(m, inst, cfg):
    """Minimise dedicated-fleet cost plus the market cost of tendered orders."""
    dedicated = pyo.quicksum(
        cfg.dedicated_cost_per_mile * (empty_miles(m, inst, k) + loaded_miles(m, inst, k))
        for k in m.TRUCKS
    )
    tendered = pyo.quicksum(float(inst.market[i]) * m.y[i] for i in m.ORDERS)
    m.total_cost = pyo.Objective(expr=dedicated + tendered, sense=pyo.minimize)
