"""NS-VLA: Layer-wise Adaptive Spectral Null-Space Isolation for VLM-to-VLA Adaptation."""

from .diagnostics import attention_entropy, linear_cka, measure_rms_drift
from .ns_lora import NSLoRALinear, inject_ns_lora, merge_ns_lora
from .projector import (
    StreamingCovarianceCollector,
    build_projector_factor,
    compute_layerwise_lambdas,
    compute_spectral_factors,
    load_calibration,
    save_calibration,
)

__all__ = [
    "NSLoRALinear",
    "StreamingCovarianceCollector",
    "attention_entropy",
    "build_projector_factor",
    "compute_layerwise_lambdas",
    "compute_spectral_factors",
    "inject_ns_lora",
    "linear_cka",
    "load_calibration",
    "measure_rms_drift",
    "merge_ns_lora",
    "save_calibration",
]

__version__ = "0.1.0"
