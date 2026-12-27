"""Owner-injected versioned allocation estimates, separate from actual billing."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ComputeRates:
    """Explicit measured-runtime allocation; never infer hardware from CE counts."""
    version: str
    hardware: str
    gpu_usd_per_second: float
    cpu_usd_per_second: float
    ram_usd_per_second: float

    def __post_init__(self) -> None:
        if not self.version or not self.hardware or any(not math.isfinite(v) or v<0 for v in
            (self.gpu_usd_per_second,self.cpu_usd_per_second,self.ram_usd_per_second)):
            raise ValueError('INVALID_COMPUTE_RATE_IDENTITY')


def estimate_compute(duration_ms: float, rates: ComputeRates | None) -> dict[str,Any]:
    """Estimate allocated service time only; initialization/idle/invoice excluded."""
    if rates is None:return {'status':'unavailable','estimated_usd':None,'actual_billed_usd':None}
    if not math.isfinite(duration_ms) or duration_ms<0:raise ValueError('INVALID_MEASURED_DURATION')
    seconds=duration_ms/1000
    components={key:seconds*getattr(rates,key+'_usd_per_second') for key in ('gpu','cpu','ram')}
    return {'status':'estimated','estimated_usd':sum(components.values()),'components_usd':components,
        'duration_ms':duration_ms,'rate_version':rates.version,'hardware':rates.hardware,'currency':'USD',
        'scope':'measured service elapsed only; excludes initialization, idle, final metadata persistence, serialization and transport',
        'actual_billed_usd':None}
