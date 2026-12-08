"""Spot-measure swaption repricing and bond martingales for the co-terminal SMM."""
from .._validation import validate_model
from ..config import Config
from ..model import SMM


def validate(model, config=Config(), *, flag_limit=5.0, refine=False):
    if not isinstance(model, SMM):
        raise TypeError("Expected a calibrated SMM")
    return validate_model(model, config, flag_limit, refine)
