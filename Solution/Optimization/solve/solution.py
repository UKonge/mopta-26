"""Read routes out of a solved model, check them against the rules, and report."""
from dataclasses import dataclass
from typing import List

import pyomo.environ as pyo

from config import Config
from data.week_instance import WeekInstance


@dataclass
class TruckRoute:
    truck: int
    carrier: str
    orders: List[int]            # local order indices in driving order
    order_numbers: list
    loaded: float
    empty: float
    earnings: float
    final_to_home: float

    @property
    def deadhead_share(self) -> float:
        total = self.loaded + self.empty
        return self.empty / total if total else 0.0


def _on(var) -> bool:
    return (pyo.value(var, exception=False) or 0.0) > 0.5


def extract_solution(m, inst: WeekInstance):
    """Return (routes, tendered_orders). Orders are local indices."""
    routes = []
    for k in range(inst.n_trucks):
        if not _on(m.u[k]):
            continue
        first = [j for j in inst.starts_for_truck[k] if _on(m.zs[k, j])]
        seq, cur = [first[0]], first[0]
        while len(seq) <= inst.n_orders:
            nxt = [j for j in inst.successors.get((cur, k), []) if _on(m.z[cur, j, k])]
            if not nxt:
                break
            cur = nxt[0]
            seq.append(cur)

        empty = float(inst.empty_from_home[k, seq[0]] + inst.empty_to_home[seq[-1], k])
        empty += sum(float(inst.empty_between[a, b]) for a, b in zip(seq, seq[1:]))
        routes.append(TruckRoute(
            truck=k, carrier=inst.carrier_names[k], orders=seq,
            order_numbers=[inst.order_numbers[i] for i in seq],
            loaded=float(sum(inst.loaded[i] for i in seq)), empty=empty,
            earnings=float(sum(inst.market[i] for i in seq)),
            final_to_home=float(inst.empty_to_home[seq[-1], k]),
        ))
    tendered = [i for i in range(inst.n_orders) if _on(m.y[i])]
    return routes, tendered


def validate_routes(routes, inst: WeekInstance, cfg: Config, tol: float = 1e-6):
    """Independent check of the driver rules. Returns a list of violation messages."""
    problems = []
    seen = {}
    for r in routes:
        if r.deadhead_share > cfg.max_deadhead_share + tol:
            problems.append(f"{r.carrier}: deadhead {r.deadhead_share:.0%}")
        if r.final_to_home > cfg.home_radius_miles + tol:
            problems.append(f"{r.carrier}: final load {r.final_to_home:.0f} miles from home")
        if r.earnings < cfg.min_weekly_earnings - tol:
            problems.append(f"{r.carrier}: earnings {r.earnings:.0f} below minimum")
        if (r.loaded + r.empty) / cfg.max_miles_per_day > cfg.home_by_day + tol:
            problems.append(f"{r.carrier}: needs more than {cfg.home_by_day} driving days")
        for i in r.orders:
            if i in seen:
                problems.append(f"order {inst.order_numbers[i]} on two routes")
            seen[i] = r.carrier
    return problems


def print_report(routes, tendered, inst: WeekInstance, cfg: Config) -> None:
    dedicated_cost = sum(cfg.dedicated_cost_per_mile * (r.loaded + r.empty) for r in routes)
    tender_cost = float(sum(inst.market[i] for i in tendered))
    baseline = float(inst.market.sum())

    print(f"\n=== Week {inst.week} ===")
    for r in routes:
        print(f"{r.carrier}: {len(r.orders)} orders, {r.loaded:.0f} loaded + {r.empty:.0f} empty miles "
              f"({r.deadhead_share:.0%} deadhead), earns {r.earnings:,.0f}")
    print(f"Trucks used: {len(routes)} of {inst.n_trucks}")
    print(f"Orders: {inst.n_orders - len(tendered)} dedicated, {len(tendered)} tendered")
    print(f"Cost: dedicated {dedicated_cost:,.0f} + tendered {tender_cost:,.0f} "
          f"= {dedicated_cost + tender_cost:,.0f} (tender everything: {baseline:,.0f})")
    problems = validate_routes(routes, inst, cfg)
    print("Rule check:", "all routes satisfy the rules" if not problems else problems)
