"""Neural networks and pre-Euler field fusion."""

from .backbones import FlowBackbone
from .division import CanonDivEncoder, CanonDivHead
from .fusion import containment_gate, linear_fusion, weighted_fusion
from .oriented_prompt_dino import OrientedPromptDINOv3
from .refiner import NestedFlowRefiner, Refinement

__all__ = [
    "CanonDivEncoder",
    "CanonDivHead",
    "FlowBackbone",
    "NestedFlowRefiner",
    "OrientedPromptDINOv3",
    "Refinement",
    "containment_gate",
    "linear_fusion",
    "weighted_fusion",
]
