"""Official Ultralytics module exports.

This package contains copies of official Ultralytics modules (Conv, C2f, SPPF, etc.)
adapted to use ModelRegistry for YAML-based model construction.
"""

from core.model.modules.official.conv import (  # noqa: F401
    Conv,
    DWConv,
    LightConv,
    RepConv,
    Concat,
    GhostConv,
    autopad,
)
from core.model.modules.official.block import (  # noqa: F401
    Bottleneck,
    GhostBottleneck,
    C2f,
    C3,
    C3x,
    C3k,
    C3k2,
    SPP,
    SPPF,
    Attention,
    PSABlock,
    PSA,
    C2PSA,
    C2fPSA,
    SCDown,
    CIB,
    C2fCIB,
    RepVGGDW,
    AConv,
    ADown,
    AAttn,
    ABlock,
    A2C2f,
    DFL,
    RepNCSPELAN4,
    ELAN1,
    SPPELAN,
    CBLinear,
    CBFuse,
    ImagePoolingAttn,
)
from core.model.modules.official.head import (  # noqa: F401
    Detect,
    v10Detect,
    Segment,
)
