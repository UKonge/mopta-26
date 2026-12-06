"""Expressions shared by several constraint blocks and the objective."""
import pyomo.environ as pyo


def empty_miles(m, inst, k):
    """Deadhead miles of truck k: home -> first pickup, between orders, last drop-off -> home."""
    between = pyo.quicksum(float(inst.empty_between[i, j]) * m.z[i, j, k]
                           for i, j in inst.arcs_for_truck[k])
    first = pyo.quicksum(float(inst.empty_from_home[k, j]) * m.zs[k, j]
                         for j in inst.starts_for_truck[k])
    last = pyo.quicksum(float(inst.empty_to_home[i, k]) * m.ze[i, k]
                        for i in inst.ends_for_truck[k])
    return between + first + last


def loaded_miles(m, inst, k):
    """Loaded miles of truck k."""
    return pyo.quicksum(float(inst.loaded[i]) * m.v[i, k] for i in inst.orders_for_truck[k])


def earnings(m, inst, k):
    """Weekly earnings of truck k, assumed to be the lane cost of the orders it delivers."""
    return pyo.quicksum(float(inst.market[i]) * m.v[i, k] for i in inst.orders_for_truck[k])
