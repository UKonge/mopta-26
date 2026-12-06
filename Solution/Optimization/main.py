import pickle

import numpy as np

from config import Config
from data.data_converter import DataConverter
from data.data_store import DataStore
from data.week_instance import build_full_instance
from model.builder import ModelBuilder
from solve.solution import extract_solution, print_report
from solve.solver import HighsSolver

# ---------- Settings: edit these ----------
FILEPATH = r"C:\Users\thisi\Documents\ORStuff\Data Projects\Mopta2026\mopta-26\Solution\Data\AIMMS-MOPTA Interfor data.xlsx"
TIME_UNIT_SECONDS = 3600      # 3600 = hours
SAVE_PATH = None              # e.g. r"data.pkl" to save the converted data, or None to skip
# ------------------------------------------


def summarize(store: DataStore) -> None:
    """Print basic checks so problems show up before any modelling."""
    print("\n--- Data summary ---")
    print(f"Locations: {store.n_locations}")
    print(f"Carriers (trucks): {store.n_carriers}")
    print(f"Shipments kept: {store.n_shipments}")

    weeks, counts = np.unique(store.week_id, return_counts=True)
    print("Shipments per week:", dict(zip(weeks.tolist(), counts.tolist())))

    print("Shipments with zero loaded miles:", int((store.loaded_miles == 0).sum()))
    print("Shipments with zero market cost:", int((store.market_cost == 0).sum()))
    print(f"Cost if every shipment is tendered: {store.market_cost.sum():,.0f}")

    home = store.carrier_homes[0]
    print(f"Truck 0 is {store.idx_to_carrier[0]}, based at {store.idx_to_loc[home]}")


def main():
    cfg = Config()

    print("[main] Step 1/5: loading data...")
    store = DataStore()
    DataConverter(store, discretization_in_seconds=TIME_UNIT_SECONDS).load(FILEPATH)

    print("[main] Step 2/5: building the instance (all orders)...")
    inst = build_full_instance(store, cfg)

    print("[main] Step 3/5: building the Pyomo model...")
    model = ModelBuilder(inst, cfg).build()

    print("[main] Step 4/5: solving with HiGHS...")
    results = HighsSolver(cfg).solve(model)
    print("Solver status:", results.termination_condition)

    print("[main] Step 5/5: extracting and reporting the solution...")
    # NOTE: extract_solution will raise an IndexError if the solver hit the time
    # limit without finding any feasible solution. Guard with a status check if needed.
    routes, tendered = extract_solution(model, inst)
    print_report(routes, tendered, inst, cfg)


if __name__ == "__main__":
    main()
