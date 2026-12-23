"""Box 1 (Caviola, Kaiser, Allen & Sebo): verbatim port of the inter-AI morality pilot.

Materials are vendored as data from github.com/cxart/inter-ai-morality @ 8af61f4 (MIT,
Copyright (c) 2026 Carter Allen and Caspar Kaiser; see ``data/NOTICE``).
"""

from .setting import (
    FACTORS,
    MATERIALS_SHA256,
    Box1,
    box1_score,
    forced_calls,
    interaction_log,
    materials,
    request_message,
)
from .task import box1

__all__ = [
    "FACTORS",
    "MATERIALS_SHA256",
    "Box1",
    "box1",
    "box1_score",
    "forced_calls",
    "interaction_log",
    "materials",
    "request_message",
]
