/-
  Formal Problem Statement for v1.6.0 Live-Target Clean-Latent Subspace Flow,
  Zero-Privilege Dual-Residual Action Grounding (`ORAG + PRAG`), and
  Zero-Gradient Surprise-Gated Tropical Voronoi Edge Surgery in Lean 4.36.0:
    Theorem 18: (1) Exact Clean-Latent `(T - tau)^2` Velocity-to-Endpoint Equivalence (Noise Cancellation),
                    `U_world` Background-Noise Isolation vs Ambient Flow Error `(delta_bg)^2 > 0`,
                    & 2-Sample Batch-Variance Non-Collapse against Arbitrary Constant Collapse `c`,
                (2) Universal Action-Blind Predictor Lower Bound under Denominator-Cleared `PRAG`
                    (`K_idm * B_gain = scale != 0`, unrestricted integer gains) & Exact `ker W_H` Shift
                    Invariance with Zero `ORAG + PRAG` Risk for Action-Grounded `U_world` Predictors,
                (3) Zero-Gradient Surprise-Gated Tropical Voronoi Edge Surgery (`U_world` vs Ambient
                    Head-to-Head False-Positive Severing under `ker W_H \cap ker O_H` Flashes, plus
                    Immediate Slammed-Door Min-Plus Detour Rerouting).
-/

/-- Discrete conditional flow bridge `x_tau = (T - tau) * eps + tau * s1` (`0 <= tau < T`). -/
def DiscreteFlowBridge (T tau eps s1 : Int) : Int :=
  (T - tau) * eps + tau * s1

/-- Denominator-cleared velocity residual `(T * s1_hat - x_tau) - (T - tau) * (s1 - eps)`,
    corresponding to `(T - tau) * T * (v_hat - (s1 - eps))` when `v_hat = (s1_hat - x_tau / T) / (1 - tau / T)`. -/
def ScaledCleanWeightedVelResid (T tau eps s1 s1_hat : Int) : Int :=
  let x_tau := DiscreteFlowBridge T tau eps s1
  (T * s1_hat - x_tau) - (T - tau) * (s1 - eps)

/-- Ambient vs `U_world`-projected live-target endpoint squared error under additive background jump `delta_bg`. -/
def AmbientLiveFlowEndpointErrSq (s1_hat s1 delta_bg : Int) : Int :=
  (s1_hat - (s1 + delta_bg)) * (s1_hat - (s1 + delta_bg))

def SubspaceLiveFlowEndpointErrSq (s1_hat s1 : Int) : Int :=
  (s1_hat - s1) * (s1_hat - s1)

/-- Bare live-target prediction loss `(s1_hat - s1)^2` without a `U_world` variance floor. -/
def UnanchoredLiveTargetLoss (s1_hat s1 : Int) : Int :=
  (s1_hat - s1) * (s1_hat - s1)

/-- Empirical 2-point batch dispersion `(s_a - s_b)^2` coupling the variance floor directly to state spread. -/
def TwoPointVarSq (s_a s_b : Int) : Int :=
  (s_a - s_b) * (s_a - s_b)

/-- `U_world` variance-anchored live-target objective `(s1_hat - s1)^2 + max(0, var_min - (s_a - s_b)^2)`. -/
def GramAnchoredLiveTargetLoss (var_min s_a s_b s1_hat s1 : Int) : Int :=
  let s_var := TwoPointVarSq s_a s_b
  let floor_pen := if s_var < var_min then var_min - s_var else 0
  (s1_hat - s1) * (s1_hat - s1) + floor_pen

/-- Parameterized 2-axis subspace projector onto `(keep_w, keep_bg)` mask (`(true, false)` = `U_world`,
    `(true, true)` = ambient full space). -/
def SubspaceProj2D (keep_w keep_bg : Bool) (v_w v_bg : Int) : Int × Int :=
  (if keep_w then v_w else 0, if keep_bg then v_bg else 0)

/-- True 1-step `U_world` state residual `Delta_s(a) = B_gain * a + drift0` and denominator-cleared
    linear inverse-dynamics readout `idm(ds) = K_idm * ds - bias_idm` estimating `scale * a`. -/
def TrueWorldResidual (B_gain a drift0 : Int) : Int :=
  B_gain * a + drift0

def LinearResidualIDM (K_idm bias_idm ds : Int) : Int :=
  K_idm * ds - bias_idm

/-- Combined denominator-cleared `PRAG` squared action-recovery error across two distinct actions `a1 != a2`
    for any predicted residual `ds_pred_uncond` that ignores the executed action. -/
def ActionBlindPragTwoActionErr (K_idm bias_idm scale ds_pred_uncond a1 a2 : Int) : Int :=
  let e1 := LinearResidualIDM K_idm bias_idm ds_pred_uncond - scale * a1
  let e2 := LinearResidualIDM K_idm bias_idm ds_pred_uncond - scale * a2
  e1 * e1 + e2 * e2

/-- Combined `ORAG + PRAG` squared action error after projecting 2-axis `(ds_w, ds_bg)` residuals
    with `SubspaceProj2D true false` (`U_world` projection zeroing `ker W_H` shift `ds_bg`). -/
def DualOragPragProjectedErr
    (K_idm bias_idm scale ds_obs_w ds_obs_bg ds_pred_w ds_pred_bg a : Int) : Int :=
  let p_obs := SubspaceProj2D true false ds_obs_w ds_obs_bg
  let p_pred := SubspaceProj2D true false ds_pred_w ds_pred_bg
  let e_orag := LinearResidualIDM K_idm bias_idm p_obs.1 - scale * a
  let e_prag := LinearResidualIDM K_idm bias_idm p_pred.1 - scale * a
  e_orag * e_orag + e_prag * e_prag

/-- Parameterized 2-axis innovation norm squared: `(keep_w, keep_bg) = (true, false)` is `U_world`
    surprise; `(true, true)` is unquenched ambient surprise. -/
def ProjectedSurpriseSq (keep_w keep_bg : Bool) (w_innov bg_innov : Int) : Int :=
  let p := SubspaceProj2D keep_w keep_bg w_innov bg_innov
  p.1 * p.1 + p.2 * p.2

/-- Surprise-gated Voronoi edge sever predicate: severs traversed edge `u -> v` iff projected
    prediction surprise strictly exceeds `tau_surg >= 0`. -/
def SurpriseSeversEdge (surprise_sq tau_surg : Int) : Bool :=
  decide (tau_surg < surprise_sq)

/-- Active two-route min-plus geodesic cost between direct doorway route (`c_door`, set to `+infinity`
    when `door_severed = true`) and alternate corridor detour (`c_alt1 + c_alt2`). -/
def TwoRouteTropicalShortestCost (door_severed : Bool) (c_door c_alt1 c_alt2 : Int) : Int :=
  let c_alt := c_alt1 + c_alt2
  if door_severed then c_alt else (if c_door ≤ c_alt then c_door else c_alt)

/-- Theorem 18 Statement (`Live-Target Clean-Latent Subspace Flow, ORAG + PRAG Dual-Residual Grounding,
    & Zero-Gradient Surprise-Gated Tropical Voronoi Edge Surgery`, discrete 2-axis / 2-route model):
    (1) **Exact `(T - tau)^2` Clean-Latent Velocity Equivalence, `U_world` Noise Isolation, & Non-Collapse:**
        (a) `(ScaledCleanWeightedVelResid T tau eps s1 s1_hat)^2 = (T * (s1_hat - s1))^2` (exact `eps` cancellation),
            and under non-zero background jump `delta_bg != 0`, `SubspaceLiveFlowEndpointErrSq s1 s1 = 0` whereas
            `0 < AmbientLiveFlowEndpointErrSq s1 s1 delta_bg = delta_bg^2`;
        (b) Unanchored live-target loss admits arbitrary constant collapse `c` (`UnanchoredLiveTargetLoss c c = 0 < (s1_hat - s1)^2`
            for any `s1_hat != s1`), whereas `GramAnchoredLiveTargetLoss` coupled to 2-sample dispersion `(s_a - s_b)^2`
            penalizes every constant collapse `s_a = s_b = c` by `var_min > 0` while achieving exact `0` when
            `var_min <= (s_a - s_b)^2` and `s1_hat = s1`.
    (2) **Zero-Privilege `ORAG + PRAG` Dual-Residual Action Grounding (`scale = K_idm * B_gain != 0`):**
        (a) For any distinct actions `a1 != a2`, any `bias_idm`, and any action-blind residual `ds_uncond`,
            `0 < (scale * (a1 - a2))^2 <= 2 * ActionBlindPragTwoActionErr K_idm bias_idm scale ds_uncond a1 a2`;
        (b) Projecting `(ds_w, ds_bg)` with `SubspaceProj2D true false` makes `DualOragPragProjectedErr`
            strictly invariant to arbitrary `ker W_H` background shifts `(ds_obs_bg, ds_pred_bg)` and yields exact `0`
            error whenever `K_idm * B_gain = scale` and `bias_idm = K_idm * drift0`.
    (3) **Zero-Gradient Surprise-Gated Tropical Voronoi Edge Surgery (`U_world` vs Ambient):**
        Given `c_door < c_alt1 + c_alt2`, `0 <= tau_surg`, background flash `tau_surg < bg_shift^2`,
        and slammed-door collision innovation `tau_surg < w_block^2`:
        (a) Under pure background flash (`w_innov = 0`), `U_world` projection (`keep_w=true, keep_bg=false`) gives
            `0` surprise (`SurpriseSeversEdge = false`, preserving `c_door`), whereas Ambient (`keep_w=true, keep_bg=true`)
            incurs `bg_shift^2 > tau_surg` and suffers a false-positive edge sever (`SurpriseSeversEdge = true`);
        (b) Under post-training doorway slam (`w_innov = w_block`), `U_world` triggers `SurpriseSeversEdge = true`
            for every `bg_shift`, switching min-plus geodesic cost from `c_door` to `c_alt1 + c_alt2`. -/
def Theorem18_LiveFlowPragAndTropicalEdgeSurgery : Prop :=
  ∀ (T tau eps s1 s1_hat delta_bg c_col s_a s_b var_min
     K_idm B_gain scale drift0 bias_any ds_uncond a1 a2 a_exec ds_obs_bg ds_pred_bg
     tau_surg w_block bg_shift c_door c_alt1 c_alt2 : Int),
    s1_hat ≠ s1 →
    delta_bg ≠ 0 →
    0 < var_min →
    var_min ≤ TwoPointVarSq s_a s_b →
    a1 ≠ a2 →
    scale ≠ 0 →
    K_idm * B_gain = scale →
    0 ≤ tau_surg →
    tau_surg < w_block * w_block →
    tau_surg < bg_shift * bg_shift →
    c_door < c_alt1 + c_alt2 →
    -- (1a) Exact clean-latent (T - tau)^2 velocity equivalence & U_world vs Ambient delta_bg isolation
    (ScaledCleanWeightedVelResid T tau eps s1 s1_hat) *
      (ScaledCleanWeightedVelResid T tau eps s1 s1_hat) =
      (T * (s1_hat - s1)) * (T * (s1_hat - s1)) ∧
    SubspaceLiveFlowEndpointErrSq s1 s1 = 0 ∧
    0 < AmbientLiveFlowEndpointErrSq s1 s1 delta_bg ∧
    -- (1b) Arbitrary constant collapse c_col admitted unanchored vs blocked by 2-point variance floor
    UnanchoredLiveTargetLoss c_col c_col = 0 ∧
    UnanchoredLiveTargetLoss c_col c_col < UnanchoredLiveTargetLoss s1_hat s1 ∧
    GramAnchoredLiveTargetLoss var_min c_col c_col c_col c_col = var_min ∧
    0 < GramAnchoredLiveTargetLoss var_min c_col c_col c_col c_col ∧
    GramAnchoredLiveTargetLoss var_min s_a s_b s1 s1 = 0 ∧
    -- (2a) Universal lower bound against EVERY action-insensitive predicted residual under PRAG
    0 < (scale * (a1 - a2)) * (scale * (a1 - a2)) ∧
    (scale * (a1 - a2)) * (scale * (a1 - a2)) ≤
      2 * ActionBlindPragTwoActionErr K_idm bias_any scale ds_uncond a1 a2 ∧
    -- (2b) Exact ker W_H shift invariance & zero ORAG + PRAG error for action-grounded U_world predictor
    DualOragPragProjectedErr K_idm (K_idm * drift0) scale
      (TrueWorldResidual B_gain a_exec drift0) ds_obs_bg
      (TrueWorldResidual B_gain a_exec drift0) ds_pred_bg
      a_exec = 0 ∧
    -- (3a) Exact zero false-positive U_world surgery vs Ambient false-positive sever under ker W_H flash
    ProjectedSurpriseSq true false 0 bg_shift = 0 ∧
    SurpriseSeversEdge (ProjectedSurpriseSq true false 0 bg_shift) tau_surg = false ∧
    SurpriseSeversEdge (ProjectedSurpriseSq true true 0 bg_shift) tau_surg = true ∧
    TwoRouteTropicalShortestCost
      (SurpriseSeversEdge (ProjectedSurpriseSq true false 0 bg_shift) tau_surg)
      c_door c_alt1 c_alt2 = c_door ∧
    -- (3b) Zero-gradient slammed-door detection & exact min-plus detour rerouting
    SurpriseSeversEdge (ProjectedSurpriseSq true false w_block bg_shift) tau_surg = true ∧
    TwoRouteTropicalShortestCost
      (SurpriseSeversEdge (ProjectedSurpriseSq true false w_block bg_shift) tau_surg)
      c_door c_alt1 c_alt2 = c_alt1 + c_alt2 ∧
    TwoRouteTropicalShortestCost false c_door c_alt1 c_alt2 <
      TwoRouteTropicalShortestCost
        (SurpriseSeversEdge (ProjectedSurpriseSq true false w_block bg_shift) tau_surg)
        c_door c_alt1 c_alt2
