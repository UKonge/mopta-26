"""Excel workbook -> DataStore."""
import numpy as np
import pandas as pd

from data.data_store import DataStore


class DataConverter:

    START = pd.Timestamp('2026-01-01')        # a Thursday
    FIRST_SUNDAY = 3                          # days from 1 Jan to Sunday 4 Jan
    WINDOW_DAYS = 6                           # delivery window opens 6 days before the due date

    def __init__(self, datastore: DataStore, discretization_in_seconds: float = 3600):
        self._datastore = datastore
        self._disc = discretization_in_seconds

    # ---------- public ----------
    def load(self, filepath: str) -> DataStore:
        tables = self._read_data(filepath)
        self._process_data(*tables)
        return self._datastore

    # ---------- internals ----------
    def _read_data(self, filepath: str):
        data = pd.read_excel(filepath, sheet_name=None)
        return (data['Locations'], data['Shipments'], data['Carriers'],
                data['Lanes'], data['Difficult Lanes'])

    def _process_data(self, locations, shipments, carriers, lanes, difficult_lanes):
        ds = self._datastore

        locations = locations.drop_duplicates('Location').reset_index(drop=True)
        loc_to_idx = {name: i for i, name in enumerate(locations['Location'])}
        carrier_to_idx = {name: k for k, name in enumerate(carriers['Carrier'])}
        n = len(locations)

        # Drop shipments with unknown locations or no due date
        valid = (shipments['Origin'].isin(loc_to_idx)
                 & shipments['Destination'].isin(loc_to_idx)
                 & shipments['Due Date'].notna())
        dropped = shipments[~valid]
        shipments = shipments[valid].reset_index(drop=True)
        print(f"Dropped {len(dropped)} shipments, kept {len(shipments)}")

        # Lanes and carriers
        o = lanes['Origin'].map(loc_to_idx)
        d = lanes['Destination'].map(loc_to_idx)
        bad = o.isna() | d.isna()
        if bad.any():
            raise ValueError(f"Unknown locations in these lanes:\n{lanes[bad]}")
        o, d = o.astype(int).to_numpy(), d.astype(int).to_numpy()

        home = carriers['Carrier Home'].map(loc_to_idx)
        if home.isna().any():
            raise ValueError(f"Unknown carrier homes:\n{carriers[home.isna()]}")
        carrier_homes = {k: int(h) for k, h in enumerate(home)}

        cost_matrix = np.zeros((n, n))
        mileage_matrix = np.zeros((n, n))
        lane_exists = np.zeros((n, n), dtype=bool)
        cost_matrix[o, d] = lanes['Cost'].to_numpy()
        mileage_matrix[o, d] = lanes['Mileage'].to_numpy()
        lane_exists[o, d] = True

        # Shipments
        so = shipments['Origin'].map(loc_to_idx).astype(int).to_numpy()
        sd = shipments['Destination'].map(loc_to_idx).astype(int).to_numpy()

        due_dates = pd.to_datetime(shipments['Due Date'])
        due_day = (due_dates - self.START).dt.days.to_numpy()
        per_day = 86400 / self._disc                       # time units in a day

        due_time = (due_dates - self.START).dt.total_seconds().to_numpy() / self._disc
        earliest = due_time - self.WINDOW_DAYS * per_day   # opens at 00:00, 6 days earlier
        latest = due_time + per_day                        # closes at the end of the due date

        week_start = self.FIRST_SUNDAY + 7 * ((due_day - self.FIRST_SUNDAY) // 7)
        week_id = (week_start - self.FIRST_SUNDAY) // 7

        missing_lane = ~lane_exists[so, sd]
        if missing_lane.any():
            print(f"Warning: {missing_lane.sum()} shipments have no row in Lanes "
                  f"(loaded miles and market cost are 0 for them)")

        # Store everything
        ds.time_unit_seconds = self._disc
        ds.n_locations, ds.n_carriers, ds.n_shipments = n, len(carriers), len(shipments)
        ds.loc_to_idx, ds.idx_to_loc = loc_to_idx, dict(enumerate(locations['Location']))
        ds.carrier_to_idx = carrier_to_idx
        ds.idx_to_carrier = dict(enumerate(carriers['Carrier']))
        ds.shipment_to_idx = {x: i for i, x in enumerate(shipments['Order Number'])}
        ds.mileage_matrix, ds.cost_matrix, ds.lane_exists = mileage_matrix, cost_matrix, lane_exists
        ds.carrier_homes = carrier_homes
        ds.shipments_matrix = np.column_stack([so, sd, due_time]).astype(int)
        ds.loaded_miles = mileage_matrix[so, sd]
        ds.market_cost = cost_matrix[so, sd]
        ds.earliest_time, ds.latest_time, ds.week_id = earliest, latest, week_id
        ds.locations, ds.difficult_lanes, ds.dropped_shipments = locations, difficult_lanes, dropped
