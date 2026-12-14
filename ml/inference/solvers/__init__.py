"""Phase 5B: Category-specific feature solvers built on the shared geometric engine."""
from ml.inference.solvers.bearing import solve_bearing
from ml.inference.solvers.flange import solve_flange
from ml.inference.solvers.spur_gear import solve_spur_gear

__all__ = ["solve_bearing", "solve_flange", "solve_spur_gear"]
