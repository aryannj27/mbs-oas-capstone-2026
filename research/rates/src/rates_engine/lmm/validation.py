"""Spot-measure swaption repricing and bond martingales for the quarterly LMM."""
from .._validation import validate_model
from ..config import Config
from ..model import LMM


def validate(model, config=Config(), *, flag_limit=5.0, refine=False):
    if not isinstance(model, LMM):
        raise TypeError("Expected a calibrated LMM")
    return validate_model(model, config, flag_limit, refine)
