from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Business rules, cost assumptions, pruning limits and solver options."""

    # --- Driver rules (from the problem statement) ---
    max_miles_per_day: float = 450.0
    min_weekly_earnings: float = 4000.0
    home_radius_miles: float = 100.0      # final delivery must be this close to home
    max_deadhead_share: float = 0.5       # empty miles / total miles
    home_by_day: float = 5.0              # home within 5 days -> last 2 days of the week off

    # --- Assumptions NOT confirmed by the data seen so far: check these ---
    dedicated_cost_per_mile: float = 2.0  # PLACEHOLDER for the cost of running a dedicated truck
    road_factor: float = 1.2              # straight-line -> road miles, used only for missing lanes

    # --- Pruning (keeps the model small; may cut off a few very long empty moves) ---
    max_empty_leg_miles: float = 150.0

    # --- Solver ---
    solver_name: str = "highs"           # external HiGHS binary (must be on PATH or set highs_executable)
    highs_executable: str = r"C:\Users\thisi\Documents\ORStuff\HiGHS\build\Release\bin\highs.exe"
    highs_threads: int = 2               # fewer threads = less memory (0 = automatic)
    time_limit_seconds: float = 600
    mip_gap: float = 0.01
