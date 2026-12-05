"""Read evidence already produced by EnNeuro experiment tools."""

from pathlib import Path

from .benchmark import read_benchmark
from .gpu import read_gpu_monitor
from .operators import read_operator_optimization
from .ps import read_ps_training
from .schema import ExpertFeedback
from .transfer import read_transfer_learning

_READERS = {
    "gpu_monitor": read_gpu_monitor,
    "operator_optimization": read_operator_optimization,
    "ps_training": read_ps_training,
    "transfer_learning": read_transfer_learning,
    "benchmark": read_benchmark,
}
EXPERT_IDS = tuple(_READERS)


def read_expert_report(expert: str, path: str | Path) -> ExpertFeedback:
    if expert not in _READERS:
        raise ValueError(f"Unknown expert {expert!r}, choose from {', '.join(EXPERT_IDS)}")
    return _READERS[expert](Path(path))
