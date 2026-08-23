"""Generic inference entry point for the coverage-directed test generator.

This is a deliberately conservative scaffold. It validates the official
interface and returns a deterministic zero action until the organizer's DUT
specification defines the action encoding and legal ranges.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

import numpy as np


_DIMENSION_PATTERNS = (
    re.compile(r"action\s*(?:vector\s*)?(?:dimension|dim)\s*[:=]\s*(\d+)", re.I),
    re.compile(r"动作(?:向量)?(?:维度|通道数)\s*[:：=]\s*(\d+)", re.I),
    re.compile(r"\bD\s*[:=]\s*(\d+)\b"),
)


def _read_text(path: str) -> str:
    """Read a UTF-8 text file and provide a useful error for bad mounts."""

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"DUT input file does not exist: {file_path}")
    return file_path.read_text(encoding="utf-8")


def _infer_action_dim(spec_text: str) -> Optional[int]:
    for pattern in _DIMENSION_PATTERNS:
        match = pattern.search(spec_text)
        if match:
            dimension = int(match.group(1))
            if dimension > 0:
                return dimension
    return None


class InferenceInterface:
    """Interface imported by the organizer's evaluation harness."""

    def __init__(self, dut_spec_path: str, covergroup_path: str):
        self.dut_spec_path = str(dut_spec_path)
        self.covergroup_path = str(covergroup_path)
        self.spec_text = _read_text(self.dut_spec_path)
        self.covergroup_text = _read_text(self.covergroup_path)

        configured_dim = os.getenv("EDA_ACTION_DIM")
        self.action_dim = int(configured_dim) if configured_dim else _infer_action_dim(self.spec_text)
        if not self.action_dim or self.action_dim <= 0:
            raise ValueError(
                "Unable to infer action dimension from dut_spec.md. "
                "Add the organizer's action mapping or set EDA_ACTION_DIM."
            )

        self._previous_covered = 0

    def predict(
        self,
        coverage_state: np.ndarray,
        step: int,
        max_steps: int,
    ) -> np.ndarray:
        """Return one valid-shaped action without updating model parameters.

        The zero action is only a format-safe placeholder. Once the official
        action encoding is available, replace ``_select_action`` with the
        coverage-directed planner while preserving this validation boundary.
        """

        state = np.asarray(coverage_state, dtype=np.float32)
        if state.ndim != 1:
            raise ValueError(f"coverage_state must be 1-D, got shape {state.shape}")
        if not np.all(np.isin(state, (0.0, 1.0))):
            raise ValueError("coverage_state must contain only 0.0 and 1.0")
        if step < 0 or max_steps <= 0 or step >= max_steps:
            raise ValueError(f"invalid step/max_steps: step={step}, max_steps={max_steps}")

        self._previous_covered = int(np.sum(state))
        action = self._select_action(state, step, max_steps)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (self.action_dim,):
            raise RuntimeError(
                f"planner returned shape {action.shape}; expected {(self.action_dim,)}"
            )
        if not np.all(np.isfinite(action)):
            raise RuntimeError("planner returned non-finite action values")
        return action

    def _select_action(
        self,
        coverage_state: np.ndarray,
        step: int,
        max_steps: int,
    ) -> np.ndarray:
        del coverage_state, step, max_steps
        return np.zeros(self.action_dim, dtype=np.float32)


__all__ = ["InferenceInterface"]
