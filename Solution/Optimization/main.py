import pickle

import numpy as np

from DataStore import DataStore
from DataConverter import DataConverter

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


def main() -> DataStore:
    store = DataStore()
    DataConverter(store, discretization_in_seconds=TIME_UNIT_SECONDS).load(FILEPATH)
    summarize(store)

    if SAVE_PATH:
        with open(SAVE_PATH, "wb") as f:
            pickle.dump(store, f)
        print(f"\nSaved to {SAVE_PATH}")

    return store


if __name__ == "__main__":
    store = main()