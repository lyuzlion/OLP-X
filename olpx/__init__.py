"""Online bidding with win/loss feedback."""
from .olp_x import OLPX
from .olp_h import OLPH
from .olp_c import OLPC

__all__ = ["OLPX", "OLPH", "OLPC"]
