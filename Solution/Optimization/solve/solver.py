import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pyomo.environ as pyo

from config import Config


class HighsSolver:
    """Solves a Pyomo model by running the HiGHS executable (cfg.highs_executable) on an LP file."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def solve(self, model):
        with tempfile.TemporaryDirectory() as tmp:
            lp_path = Path(tmp) / "model.lp"
            sol_path = Path(tmp) / "solution.sol"
            print("[solve] Writing LP file...")
            _, smap_id = model.write(str(lp_path), io_options={"symbolic_solver_labels": True})
            symbol_map = model.solutions.symbol_map[smap_id]
            print(f"[solve] LP file written ({lp_path.stat().st_size / 1e6:.1f} MB). Starting HiGHS "
                  f"(time limit {self.cfg.time_limit_seconds}s, gap {self.cfg.mip_gap})...")

            opt_path = Path(tmp) / "highs.opt"
            opt_path.write_text(f"time_limit = {self.cfg.time_limit_seconds}\n"
                                f"mip_rel_gap = {self.cfg.mip_gap}\n"
                                f"threads = {self.cfg.highs_threads}\n")
            cmd = [
                self.cfg.highs_executable,
                "--model_file", str(lp_path),
                "--solution_file", str(sol_path),
                "--options_file", str(opt_path),
            ]
            subprocess.run(cmd, check=True)   # HiGHS log streams to the console

            print("[solve] HiGHS finished. Loading solution into the model...")
            status = self._load_solution(sol_path, symbol_map)
        return SimpleNamespace(termination_condition=status)

    @staticmethod
    def _load_solution(sol_path: Path, symbol_map) -> str:
        if not sol_path.exists():
            return "no solution file"
        lines = sol_path.read_text().splitlines()
        status = lines[lines.index("Model status") + 1].strip() if "Model status" in lines else "unknown"

        in_columns = False
        for line in lines:
            if line.startswith("# Columns"):
                in_columns = True
                continue
            if line.startswith("#"):
                in_columns = False
                continue
            if in_columns and line.strip():
                name, value = line.rsplit(None, 1)
                var = symbol_map.bySymbol.get(name)
                if var is not None and hasattr(var, "set_value"):
                    var.set_value(float(value), skip_validation=True)
        return status
