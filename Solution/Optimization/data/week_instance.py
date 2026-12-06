"""Per-week problem data and the sparse index sets the model is built on.

Everything is indexed locally: orders 0..n_orders-1 and trucks 0..n_trucks-1.
Times are in days from the start of the week (Sunday 00:00).
"""
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from config import Config
from data.data_converter import DataConverter
from data.data_store import DataStore


EARTH_RADIUS_MILES = 3958.8


def distance_matrix(store: DataStore, road_factor: float) -> np.ndarray:
    """Lane mileage where it exists, straight-line miles * road_factor elsewhere."""
    lat = np.radians(store.locations['Latitude'].to_numpy())
    lon = np.radians(store.locations['Longitude'].to_numpy())
    a = (np.sin((lat[:, None] - lat) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
    estimate = 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.minimum(a, 1.0))) * road_factor
    dist = np.where(store.lane_exists, store.mileage_matrix, estimate)
    np.fill_diagonal(dist, 0.0)
    return dist


@dataclass
class WeekInstance:
    week: int
    n_orders: int
    n_trucks: int
    order_numbers: list
    carrier_names: List[str]
    max_miles_per_day: float

    # Order data
    loaded: np.ndarray            # loaded miles l_i
    market: np.ndarray            # market cost m_i
    t_min: np.ndarray             # earliest possible delivery time (days)
    t_max: np.ndarray             # latest allowed delivery time (days)

    # Distances
    empty_between: np.ndarray     # [i, j] drop-off of i -> pickup of j
    empty_from_home: np.ndarray   # [k, j] home of truck k -> pickup of j
    empty_to_home: np.ndarray     # [i, k] drop-off of i -> home of truck k

    # Sparse index sets
    assignments: List[Tuple[int, int]]       # (order, truck): truck may serve the order
    arcs: List[Tuple[int, int, int]]         # (i, j, truck): j directly after i
    start_arcs: List[Tuple[int, int]]        # (truck, order): first order of the route
    end_arcs: List[Tuple[int, int]]          # (order, truck): last order; within the home radius

    # Lookups derived from the sets above
    trucks_for_order: List[List[int]]
    orders_for_truck: List[List[int]]
    arcs_for_truck: List[List[Tuple[int, int]]]
    starts_for_truck: List[List[int]]
    ends_for_truck: List[List[int]]
    successors: Dict[Tuple[int, int], List[int]]    # (i, k) -> [j, ...]
    predecessors: Dict[Tuple[int, int], List[int]]  # (j, k) -> [i, ...]
    start_set: Set[Tuple[int, int]]
    end_set: Set[Tuple[int, int]]

    def travel_days(self, i: int, j: int) -> float:
        """Days to drive from the drop-off of i to the pickup of j and deliver j."""
        return float(self.empty_between[i, j] + self.loaded[j]) / self.max_miles_per_day

    def first_leg_days(self, k: int, j: int) -> float:
        return float(self.empty_from_home[k, j] + self.loaded[j]) / self.max_miles_per_day

    def return_days(self, i: int, k: int) -> float:
        return float(self.empty_to_home[i, k]) / self.max_miles_per_day


def build_week_instance(store: DataStore, week: int, cfg: Config) -> WeekInstance:
    dist = distance_matrix(store, cfg.road_factor)
    v, home_by = cfg.max_miles_per_day, cfg.home_by_day

    # --- Orders of this week ---
    sel = np.flatnonzero(store.week_id == week)
    so = store.shipments_matrix[sel, 0]
    sd = store.shipments_matrix[sel, 1]
    has_lane = store.lane_exists[so, sd]
    if not has_lane.all():
        print(f"Week {week}: excluding {int((~has_lane).sum())} orders with no market rate in Lanes")
        sel, so, sd = sel[has_lane], so[has_lane], sd[has_lane]

    n_orders, n_trucks = len(sel), store.n_carriers
    loaded = np.maximum(dist[so, sd], 1.0)   # at least 1 mile, so every leg takes positive time
    market = store.cost_matrix[so, sd]

    # --- Time windows, in days from the week start ---
    per_day = 86400 / store.time_unit_seconds
    week_start = DataConverter.FIRST_SUNDAY + 7 * week
    earliest = store.earliest_time[sel] / per_day - week_start
    latest = store.latest_time[sel] / per_day - week_start
    t_min = np.maximum(earliest, loaded / v)
    t_max = np.minimum(latest, home_by)
    window_ok = t_min <= t_max
    t_max = np.maximum(t_max, t_min)         # keeps variable bounds valid for tender-only orders

    # --- Distances ---
    homes = np.array([store.carrier_homes[k] for k in range(n_trucks)])
    empty_from_home = dist[homes[:, None], so[None, :]]      # K x I
    empty_to_home = dist[sd[:, None], homes[None, :]]        # I x K
    empty_between = dist[sd[:, None], so[None, :]]           # I x I

    # --- Which truck can serve which order at all (necessary conditions only) ---
    round_trip_days = (empty_from_home + loaded[None, :] + empty_to_home.T) / v
    usable = (round_trip_days <= home_by) & window_ok[None, :]          # K x I

    first_days = (empty_from_home + loaded[None, :]) / v
    start_ok = (usable & (empty_from_home <= cfg.max_empty_leg_miles)
                & (first_days <= t_max[None, :]))

    return_days = empty_to_home.T / v
    end_ok = (usable & (empty_to_home.T <= cfg.home_radius_miles)       # final load near home
              & (t_min[None, :] + return_days <= home_by))

    arc_days = (empty_between + loaded[None, :]) / v
    arc_ok = ((empty_between <= cfg.max_empty_leg_miles)
              & (t_min[:, None] + arc_days <= t_max[None, :]))
    np.fill_diagonal(arc_ok, False)

    # --- Sparse index sets ---
    assignments, arcs, start_arcs, end_arcs = [], [], [], []
    for k in range(n_trucks):
        assignments += [(int(i), k) for i in np.flatnonzero(usable[k])]
        start_arcs += [(k, int(j)) for j in np.flatnonzero(start_ok[k])]
        end_arcs += [(int(i), k) for i in np.flatnonzero(end_ok[k])]
        ii, jj = np.nonzero(arc_ok & usable[k][:, None] & usable[k][None, :])
        arcs += [(int(i), int(j), k) for i, j in zip(ii, jj)]

    # --- Lookups ---
    trucks_for_order = [[] for _ in range(n_orders)]
    orders_for_truck = [[] for _ in range(n_trucks)]
    for i, k in assignments:
        trucks_for_order[i].append(k)
        orders_for_truck[k].append(i)

    arcs_for_truck = [[] for _ in range(n_trucks)]
    successors: Dict[Tuple[int, int], List[int]] = {}
    predecessors: Dict[Tuple[int, int], List[int]] = {}
    for i, j, k in arcs:
        arcs_for_truck[k].append((i, j))
        successors.setdefault((i, k), []).append(j)
        predecessors.setdefault((j, k), []).append(i)

    starts_for_truck = [[] for _ in range(n_trucks)]
    for k, j in start_arcs:
        starts_for_truck[k].append(j)
    ends_for_truck = [[] for _ in range(n_trucks)]
    for i, k in end_arcs:
        ends_for_truck[k].append(i)

    inverse = {idx: num for num, idx in store.shipment_to_idx.items()}
    print(f"Week {week}: {n_orders} orders, {n_trucks} trucks | "
          f"{len(assignments)} order-truck pairs, {len(arcs)} arcs, "
          f"{len(start_arcs)} starts, {len(end_arcs)} ends")

    return WeekInstance(
        week=week, n_orders=n_orders, n_trucks=n_trucks,
        order_numbers=[inverse[int(g)] for g in sel],
        carrier_names=[store.idx_to_carrier[k] for k in range(n_trucks)],
        max_miles_per_day=v,
        loaded=loaded, market=market, t_min=t_min, t_max=t_max,
        empty_between=empty_between, empty_from_home=empty_from_home, empty_to_home=empty_to_home,
        assignments=assignments, arcs=arcs, start_arcs=start_arcs, end_arcs=end_arcs,
        trucks_for_order=trucks_for_order, orders_for_truck=orders_for_truck,
        arcs_for_truck=arcs_for_truck, starts_for_truck=starts_for_truck,
        ends_for_truck=ends_for_truck, successors=successors, predecessors=predecessors,
        start_set=set(start_arcs), end_set=set(end_arcs),
    )


def build_full_instance(store: DataStore, cfg: Config) -> WeekInstance:
    """Build a single problem instance covering all orders.

    Times are absolute days from FIRST_SUNDAY (the global epoch).  The 5-day
    home-by rule is enforced by the model's HomeReturnConstraints via the
    per-truck departure variable D[k] added in ModelBuilder, so we do NOT cap
    t_max at home_by_day here.
    """
    dist = distance_matrix(store, cfg.road_factor)
    v, home_by = cfg.max_miles_per_day, cfg.home_by_day

    # --- All orders ---
    sel = np.arange(store.n_shipments)
    so = store.shipments_matrix[sel, 0]
    sd = store.shipments_matrix[sel, 1]
    has_lane = store.lane_exists[so, sd]
    if not has_lane.all():
        print(f"Full instance: excluding {int((~has_lane).sum())} orders with no market rate in Lanes")
        sel, so, sd = sel[has_lane], so[has_lane], sd[has_lane]

    n_orders, n_trucks = len(sel), store.n_carriers
    loaded = np.maximum(dist[so, sd], 1.0)
    market = store.cost_matrix[so, sd]

    # --- Absolute time windows (days from FIRST_SUNDAY = day 0) ---
    per_day = 86400 / store.time_unit_seconds
    earliest = store.earliest_time[sel] / per_day
    latest = store.latest_time[sel] / per_day
    t_min = np.maximum(earliest, loaded / v)
    t_max = latest
    window_ok = t_min <= t_max
    t_max = np.maximum(t_max, t_min)

    # --- Distances ---
    homes = np.array([store.carrier_homes[k] for k in range(n_trucks)])
    empty_from_home = dist[homes[:, None], so[None, :]]      # K x I
    empty_to_home   = dist[sd[:, None], homes[None, :]]      # I x K
    empty_between   = dist[sd[:, None], so[None, :]]         # I x I

    # --- Feasibility (necessary conditions only) ---
    round_trip_days = (empty_from_home + loaded[None, :] + empty_to_home.T) / v
    usable = (round_trip_days <= home_by) & window_ok[None, :]           # K x I

    # start: empty leg from home is short enough; truck can physically complete a round trip
    start_ok = usable & (empty_from_home <= cfg.max_empty_leg_miles)     # K x I
    # end: drop-off is within the home radius (the 5-day deadline is a model constraint via D[k])
    end_ok = usable & (empty_to_home.T <= cfg.home_radius_miles)          # K x I

    arc_days = (empty_between + loaded[None, :]) / v
    arc_ok = ((empty_between <= cfg.max_empty_leg_miles)
              & (t_min[:, None] + arc_days <= t_max[None, :]))
    np.fill_diagonal(arc_ok, False)

    # --- Sparse index sets ---
    assignments, arcs, start_arcs, end_arcs = [], [], [], []
    for k in range(n_trucks):
        assignments += [(int(i), k) for i in np.flatnonzero(usable[k])]
        start_arcs  += [(k, int(j)) for j in np.flatnonzero(start_ok[k])]
        end_arcs    += [(int(i), k) for i in np.flatnonzero(end_ok[k])]
        ii, jj = np.nonzero(arc_ok & usable[k][:, None] & usable[k][None, :])
        arcs += [(int(i), int(j), k) for i, j in zip(ii, jj)]

    # --- Lookups ---
    trucks_for_order = [[] for _ in range(n_orders)]
    orders_for_truck = [[] for _ in range(n_trucks)]
    for i, k in assignments:
        trucks_for_order[i].append(k)
        orders_for_truck[k].append(i)

    arcs_for_truck = [[] for _ in range(n_trucks)]
    successors: Dict[Tuple[int, int], List[int]] = {}
    predecessors: Dict[Tuple[int, int], List[int]] = {}
    for i, j, k in arcs:
        arcs_for_truck[k].append((i, j))
        successors.setdefault((i, k), []).append(j)
        predecessors.setdefault((j, k), []).append(i)

    starts_for_truck = [[] for _ in range(n_trucks)]
    for k, j in start_arcs:
        starts_for_truck[k].append(j)
    ends_for_truck = [[] for _ in range(n_trucks)]
    for i, k in end_arcs:
        ends_for_truck[k].append(i)

    inverse = {idx: num for num, idx in store.shipment_to_idx.items()}
    print(f"Full instance: {n_orders} orders, {n_trucks} trucks | "
          f"{len(assignments)} order-truck pairs, {len(arcs)} arcs, "
          f"{len(start_arcs)} starts, {len(end_arcs)} ends")

    return WeekInstance(
        week=-1, n_orders=n_orders, n_trucks=n_trucks,
        order_numbers=[inverse[int(g)] for g in sel],
        carrier_names=[store.idx_to_carrier[k] for k in range(n_trucks)],
        max_miles_per_day=v,
        loaded=loaded, market=market, t_min=t_min, t_max=t_max,
        empty_between=empty_between, empty_from_home=empty_from_home, empty_to_home=empty_to_home,
        assignments=assignments, arcs=arcs, start_arcs=start_arcs, end_arcs=end_arcs,
        trucks_for_order=trucks_for_order, orders_for_truck=orders_for_truck,
        arcs_for_truck=arcs_for_truck, starts_for_truck=starts_for_truck,
        ends_for_truck=ends_for_truck, successors=successors, predecessors=predecessors,
        start_set=set(start_arcs), end_set=set(end_arcs),
    )
