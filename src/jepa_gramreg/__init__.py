"""jepa-gramreg: Controllability-Gramian regularization and planner interfaces for JEPA world models."""

from jepa_gramreg.atlas import (
    AtlasDiagnostics,
    AtlasGramReg,
    LocalChartLQRAtlas,
    farthest_point_chart_indices,
    fit_affine_dynamics_ridge,
)
from jepa_gramreg.gramreg import (
    BalancedGramReg,
    GramRegDiagnostics,
    balanced_gramreg_loss,
)
from jepa_gramreg.integrations import (
    EBJEPAGramRegLoss,
    LeJEPAGramRegLoss,
    NullspaceGramianAdapter,
    require_upstream_license_opt_in,
)
from jepa_gramreg.interfaces import (
    AsymmetricQuasimetricHead,
    BlockSumRoundTripDriftTrigger,
    DirectedLatentMetric,
    DriftDecision,
    DriftTrigger,
    EuclideanLatentMetric,
    GramianMahalanobisMetric,
    WaypointAdapter,
    WaypointStepResult,
)
from jepa_gramreg.numerics import (
    RiccatiResult,
    compute_controllability_gramian,
    compute_gramian_spectrum_fast,
    effective_rank,
    estimate_linear_dynamics_ridge,
    ledoit_wolf_covariance,
    safe_symmetric_eigh,
    solve_discrete_lqr_guarded,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "AsymmetricQuasimetricHead",
    "AtlasDiagnostics",
    "AtlasGramReg",
    "BalancedGramReg",
    "BlockSumRoundTripDriftTrigger",
    "DirectedLatentMetric",
    "DriftDecision",
    "DriftTrigger",
    "EBJEPAGramRegLoss",
    "EuclideanLatentMetric",
    "GramRegDiagnostics",
    "GramianMahalanobisMetric",
    "LeJEPAGramRegLoss",
    "LocalChartLQRAtlas",
    "NullspaceGramianAdapter",
    "RiccatiResult",
    "WaypointAdapter",
    "WaypointStepResult",
    "balanced_gramreg_loss",
    "compute_controllability_gramian",
    "compute_gramian_spectrum_fast",
    "effective_rank",
    "estimate_linear_dynamics_ridge",
    "farthest_point_chart_indices",
    "ledoit_wolf_covariance",
    "require_upstream_license_opt_in",
    "safe_symmetric_eigh",
    "solve_discrete_lqr_guarded",
]
