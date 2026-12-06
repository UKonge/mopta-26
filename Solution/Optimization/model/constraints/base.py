from abc import ABC, abstractmethod


class ConstraintBlock(ABC):
    """One family of constraints. A subclass adds its Pyomo components to the model."""

    @abstractmethod
    def add(self, m, inst, cfg) -> None:
        """Add this family's constraints to model `m`, using week data `inst` and settings `cfg`."""
