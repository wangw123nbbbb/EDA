"""Run the interface smoke test without requiring an organizer DUT."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.inference import InferenceInterface  # noqa: E402


def main() -> None:
    fixture_dir = ROOT / "tests" / "fixtures"
    inference = InferenceInterface(
        str(fixture_dir / "dut_spec.md"),
        str(fixture_dir / "covergroup.svh"),
    )
    state = np.zeros(4, dtype=np.float32)
    action = inference.predict(state, step=0, max_steps=100)

    assert action.shape == (3,)
    assert action.dtype == np.float32
    print("interface smoke test passed")
    print(f"action shape: {action.shape}")
    print(f"action dtype: {action.dtype}")
    print(f"action: {action.tolist()}")


if __name__ == "__main__":
    main()
