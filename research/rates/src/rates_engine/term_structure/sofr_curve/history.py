from __future__ import annotations

from dataclasses import dataclass

from .state import CurveState


@dataclass
class HistoricalRunner:
    calibrator: object

    def run(self, snapshots):
        """Sequentially calibrate snapshots, using prior state for initialization."""
        results = []
        states = []
        previous = None
        for snap in snapshots:
            result = self.calibrator.calibrate(snap, previous_state=previous)
            state = CurveState.from_calibration(snap, result)
            results.append(result)
            states.append(state)
            previous = state
        return results, states
