from __future__ import annotations

from dataclasses import replace


def bump_snapshot(snapshot, family: str, index: int, bp: float = 1.0):
    """Return an immutable market snapshot with one quote bumped by `bp` basis points.

    For futures, a +1bp rate bump corresponds to a -0.01 futures-price bump.
    """
    dr = bp * 1e-4
    family = family.lower()
    if family == "fed_funds_futures":
        items = list(snapshot.fed_funds_futures)
        items[index] = replace(items[index], price=items[index].price - 100.0 * dr)
        return replace(snapshot, fed_funds_futures=tuple(items))
    if family == "sofr_futures":
        items = list(snapshot.sofr_futures)
        items[index] = replace(items[index], price=items[index].price - 100.0 * dr)
        return replace(snapshot, sofr_futures=tuple(items))
    if family == "sofr_swaps":
        items = list(snapshot.sofr_swaps)
        items[index] = replace(items[index], fixed_rate=items[index].fixed_rate + dr)
        return replace(snapshot, sofr_swaps=tuple(items))
    raise ValueError("family must be fed_funds_futures, sofr_futures, or sofr_swaps")


def recalibrated_bump(calibrator, snapshot, family: str, index: int, bp: float = 1.0, previous_state=None):
    bumped = bump_snapshot(snapshot, family, index, bp)
    return calibrator.calibrate(bumped, previous_state=previous_state)
