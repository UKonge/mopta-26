"""Assembles the Pyomo model: sets, variables, constraint blocks, objective."""
import time

import pyomo.environ as pyo

from config import Config
from data.week_instance import WeekInstance
from model.constraints import default_blocks
from model.objective import add_objective


class ModelBuilder:
    def __init__(self, inst: WeekInstance, cfg: Config, blocks=None):
        self.inst = inst
        self.cfg = cfg
        self.blocks = blocks if blocks is not None else default_blocks()

    def build(self) -> pyo.ConcreteModel:
        t0 = time.time()
        m = pyo.ConcreteModel(name=f"dedicated_routing_week_{self.inst.week}")
        print("[build] Adding sets...")
        self._add_sets(m)
        print("[build] Adding variables...")
        self._add_variables(m)
        n_vars = sum(1 for _ in m.component_data_objects(pyo.Var))
        print(f"[build]   {n_vars:,} variables")
        for block in self.blocks:
            name = type(block).__name__
            before = sum(1 for _ in m.component_data_objects(pyo.Constraint))
            t = time.time()
            print(f"[build] Adding {name}...")
            block.add(m, self.inst, self.cfg)
            after = sum(1 for _ in m.component_data_objects(pyo.Constraint))
            print(f"[build]   {name}: +{after - before:,} constraints ({time.time() - t:.1f}s)")
        print("[build] Adding objective...")
        add_objective(m, self.inst, self.cfg)
        print(f"[build] Done: {n_vars:,} variables, {after:,} constraints in {time.time() - t0:.1f}s")
        return m

    def _add_sets(self, m):
        inst = self.inst
        m.ORDERS = pyo.Set(initialize=range(inst.n_orders))
        m.TRUCKS = pyo.Set(initialize=range(inst.n_trucks))
        m.ASSIGN = pyo.Set(dimen=2, initialize=inst.assignments)    # (order, truck)
        m.ARCS = pyo.Set(dimen=3, initialize=inst.arcs)             # (i, j, truck)
        m.STARTS = pyo.Set(dimen=2, initialize=inst.start_arcs)     # (truck, order)
        m.ENDS = pyo.Set(dimen=2, initialize=inst.end_arcs)         # (order, truck)

    def _add_variables(self, m):
        inst = self.inst
        m.v = pyo.Var(m.ASSIGN, domain=pyo.Binary)    # truck k serves order i
        m.z = pyo.Var(m.ARCS, domain=pyo.Binary)      # truck k serves j right after i
        m.zs = pyo.Var(m.STARTS, domain=pyo.Binary)   # j is the first order of truck k
        m.ze = pyo.Var(m.ENDS, domain=pyo.Binary)     # i is the last order of truck k
        m.u = pyo.Var(m.TRUCKS, domain=pyo.Binary)    # truck k is used
        m.y = pyo.Var(m.ORDERS, domain=pyo.Binary)    # order i is tendered to the market
        # Delivery time in days from the week start. Its bounds are the delivery window.
        m.T = pyo.Var(m.ORDERS, bounds=lambda m, i: (float(inst.t_min[i]), float(inst.t_max[i])))
        # Departure time of each truck from home (days from the global epoch).
        # In a weekly instance epoch = week start, so D[k] is bounded to [0, home_by_day].
        t_max_global = float(inst.t_max.max())
        m.D = pyo.Var(m.TRUCKS, within=pyo.NonNegativeReals,
                      bounds=lambda m, k: (0.0, t_max_global))
