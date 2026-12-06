from model.constraints.base import ConstraintBlock
from model.constraints.assignment import CoverageConstraints, FlowConservation, TruckStartEnd
from model.constraints.timing import TimingConstraints, HomeReturnConstraints
from model.constraints.driver_rules import DeadheadConstraints, EarningsConstraints


def default_blocks():
    """The constraint families used by default. Remove or add blocks to experiment."""
    return [
        CoverageConstraints(),
        FlowConservation(),
        TruckStartEnd(),
        TimingConstraints(),
        HomeReturnConstraints(),
        DeadheadConstraints(),
        EarningsConstraints(),
    ]


__all__ = ["ConstraintBlock", "default_blocks"]
