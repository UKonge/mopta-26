"""Container for all converted data."""
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd


@dataclass
class DataStore:
    # Sizes
    n_locations: int = 0
    n_carriers: int = 0
    n_shipments: int = 0
    time_unit_seconds: float = 3600.0

    # Name <-> ID lookups
    loc_to_idx: Dict[str, int] = None
    idx_to_loc: Dict[int, str] = None
    carrier_to_idx: Dict[str, int] = None
    idx_to_carrier: Dict[int, str] = None
    shipment_to_idx: Dict[Any, int] = None

    # Network
    mileage_matrix: np.ndarray = None      # n x n, miles
    cost_matrix: np.ndarray = None         # n x n, market cost per load
    lane_exists: np.ndarray = None         # n x n, True where the Lanes sheet has a row

    # Carriers
    carrier_homes: Dict[int, int] = None   # carrier ID -> home location ID

    # Shipments (row i = order i)
    shipments_matrix: np.ndarray = None    # columns: origin ID, destination ID, due time
    loaded_miles: np.ndarray = None
    market_cost: np.ndarray = None
    earliest_time: np.ndarray = None       # window opens (time units from 1 Jan 2026 00:00)
    latest_time: np.ndarray = None         # window closes
    week_id: np.ndarray = None             # 0 = week starting Sunday 4 Jan 2026

    # Raw tables
    locations: pd.DataFrame = None
    difficult_lanes: pd.DataFrame = None
    dropped_shipments: pd.DataFrame = None
