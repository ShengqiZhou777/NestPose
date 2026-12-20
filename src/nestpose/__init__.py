"""NestPose nested instance segmentation."""

from .flow_router import (
    CrossScaleFlowRouter,
    build_disagreement_features,
    infer_tiled_flow_router,
    load_flow_router,
    save_flow_router,
)
from .models import (
    CanonDivHead,
    NestedFlowRefiner,
    containment_gate,
    linear_fusion,
    weighted_fusion,
)

__version__ = "1.0.0"
__all__ = [
    "CanonDivHead",
    "CrossScaleFlowRouter",
    "NestedFlowRefiner",
    "build_disagreement_features",
    "containment_gate",
    "infer_tiled_flow_router",
    "linear_fusion",
    "load_flow_router",
    "save_flow_router",
    "weighted_fusion",
]
