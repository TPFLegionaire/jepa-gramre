/-
  Formal Problem Statement for v1.8.0 / LeRobot v0.8.0:
    Theorem 20: (1) Non-Monotone Causal-Latch Multi-Stage Ambiguity (`b: 0 -> b_open -> 0`) vs.
                    Voronoi-Witnessed Subgoal-Routed 1-Step `PRAG`-Reflow in `U_world`,
                (2) Universal Multi-Object Permutation Aliasing of Global Patch-Mean Pooling
                    (`DINO-WM`) & Unweighted Dual-Camera Blackout Collapse vs. Keypoint-Spotlight
                    Readout + Precision-Gated `U_world` Belief Permanence,
                (3) Channel-Wise Affine Photometric (`a_gain * x + b_off`) Local Center-Surround
                    Invariance vs. Static Clean-Template Offset Bias.
-/

/-- 2-coordinate `U_world` state `(b_latch, q_drw)` for an interlocking button-locked mechanism
    (e.g., `OGBench visual-scene-v0` where `b_latch = 0` mechanically locks `q_drw`). -/
structure LatchDrawerState where
  b : Int
  q : Int

/-- Ambient latent observation pairing `U_world` state `s` with `ker W_H` clutter `z_bg`. -/
def ProjectLatchWorld20 (s : LatchDrawerState) (_z_bg : Int) : LatchDrawerState :=
  s

/-- Physical interlocking transition: button state shifts by `u_btn`, while drawer position `q`
    can move ONLY when `s.b != 0` (unlocked). -/
def StepLatchDrawer (s : LatchDrawerState) (u_btn u_drw : Int) : LatchDrawerState :=
  { b := s.b + u_btn,
    q := cond (decide (s.b = 0)) s.q (s.q + u_drw) }

/-- Direct terminal-goal 1-step policy conditioned solely on terminal difference `s_goal - s_curr`
    inside `U_world` (without intermediate Voronoi subgoal routing). -/
def DirectTerminalOneStepAct (K_b K_q : Int) (s_curr s_goal : LatchDrawerState) : Int × Int :=
  (K_b * (s_goal.b - s_curr.b), K_q * (s_goal.q - s_curr.q))

/-- 3-stage closed-loop rollout of the direct terminal-goal 1-step policy from `s0`. -/
def RolloutDirectTerminal3 (K_b K_q : Int) (s0 s_goal : LatchDrawerState) : LatchDrawerState :=
  let a0 := DirectTerminalOneStepAct K_b K_q s0 s_goal
  let s1 := StepLatchDrawer s0 a0.1 a0.2
  let a1 := DirectTerminalOneStepAct K_b K_q s1 s_goal
  let s2 := StepLatchDrawer s1 a1.1 a1.2
  let a2 := DirectTerminalOneStepAct K_b K_q s2 s_goal
  StepLatchDrawer s2 a2.1 a2.2

/-- Squared `U_world` terminal tracking error `(s.b - s_goal.b)^2 + (s.q - s_goal.q)^2`. -/
def LatchDrawerErrSq (s s_goal : LatchDrawerState) : Int :=
  let db := s.b - s_goal.b
  let dq := s.q - s_goal.q
  db * db + dq * dq

/-- Physical transition witness predicate: `s_src -> s_dst` is witnessed in offline data iff
    there exist motor commands `(u_btn, u_drw)` with `StepLatchDrawer s_src u_btn u_drw = s_dst`.
    In particular, `(0, 0) -> (0, q_target)` (`q_target != 0`) is NEVER witnessed (`q' = 0 != q_target`). -/
def DirectLockBypassPossible (q_target u_btn u_drw : Int) : Bool :=
  let s1 := StepLatchDrawer { b := 0, q := 0 } u_btn u_drw
  decide (s1.b = 0 ∧ s1.q = q_target)

/-- Voronoi-witnessed geodesic subgoal router in `U_world`: routes `(0, 0) -> (b_open, 0)` (unlock),
    `(b_open, 0) -> (b_open, q_target)` (open drawer), and `(b_open, q_target) -> (0, q_target)` (relock),
    remaining invariant to arbitrary ambient `ker W_H` background clutter `z_bg`, `z_bg_goal`. -/
def SelectVoronoiSubgoal20 (b_open : Int) (s_obs s_goal_obs : LatchDrawerState) (z_bg z_bg_goal : Int) :
    LatchDrawerState :=
  let s := ProjectLatchWorld20 s_obs z_bg
  let g := ProjectLatchWorld20 s_goal_obs z_bg_goal
  cond (decide (s.b = 0) && decide (s.q ≠ g.q))
    { b := b_open, q := s.q }
    (cond (decide (s.q ≠ g.q)) { b := s.b, q := g.q } g)

/-- Hindsight-waypoint-calibrated 1-step `PRAG`-Reflow student `a = w_sub - P_world(z)` executing in `O(1)`. -/
def WaypointOneStepReflowAct (s_obs : LatchDrawerState) (z_bg : Int) (w_sub : LatchDrawerState) : Int × Int :=
  let s := ProjectLatchWorld20 s_obs z_bg
  (w_sub.b - s.b, w_sub.q - s.q)

/-- 3-stage closed-loop rollout of Voronoi-subgoal-routed 1-step `PRAG`-Reflow under time-varying
    ambient background/distractor shifts `(z_bg0, z_bg1, z_bg2, z_bg_goal)`. -/
def RolloutVoronoiReflow3
    (b_open : Int)
    (s0 s_goal : LatchDrawerState)
    (z_bg0 z_bg1 z_bg2 z_bg_goal : Int) : LatchDrawerState :=
  let w0 := SelectVoronoiSubgoal20 b_open s0 s_goal z_bg0 z_bg_goal
  let a0 := WaypointOneStepReflowAct s0 z_bg0 w0
  let s1 := StepLatchDrawer s0 a0.1 a0.2
  let w1 := SelectVoronoiSubgoal20 b_open s1 s_goal z_bg1 z_bg_goal
  let a1 := WaypointOneStepReflowAct s1 z_bg1 w1
  let s2 := StepLatchDrawer s1 a1.1 a1.2
  let w2 := SelectVoronoiSubgoal20 b_open s2 s_goal z_bg2 z_bg_goal
  let a2 := WaypointOneStepReflowAct s2 z_bg2 w2
  StepLatchDrawer s2 a2.1 a2.2

/-- Global patch-sum / patch-mean pooling across a 2-slot spatial token grid `[tok_slot0, tok_slot1]`
    (`DINO-WM` spatial average pooling, denominator-cleared by `N_patches = 2`). -/
def GlobalPatchSumPool2 (tok_slot0 tok_slot1 : Int) : Int :=
  tok_slot0 + tok_slot1

/-- Combined squared target-localization regret of any policy actions `(a_sceneA, a_sceneB)` when the
    target object (`Bread`) occupies `-L_slot` in Scene A and `+L_slot` in Scene B. -/
def TwoSceneObjectRegretSq (a_sceneA a_sceneB L_slot : Int) : Int :=
  (a_sceneA - (-L_slot)) * (a_sceneA - (-L_slot)) +
  (a_sceneB - L_slot) * (a_sceneB - L_slot)

/-- Spatial-spotlight keypoint expected coordinate readout `(w0 * (-L_slot) + w1 * L_slot)` for
    normalized keypoint attention weights `(w0, w1)`. -/
def SpotlightKeypointCoord2 (w0 w1 L_slot : Int) : Int :=
  w0 * (-L_slot) + w1 * L_slot

/-- Unweighted dual-camera concatenation readout error `(w_av * z_av + w_wr * z_wr) - (w_av + w_wr) * z_true`. -/
def UnweightedDualCamErrSq (w_av w_wr z_av z_wr z_true : Int) : Int :=
  let diff := (w_av * z_av + w_wr * z_wr) - (w_av + w_wr) * z_true
  diff * diff

/-- Denominator-cleared precision-gated `U_world` Kalman belief residual:
    `(tau_prior * w_prior + g_av * tau_av * z_av + g_wr * tau_wr * z_wr) - (tau_prior + g_av * tau_av + g_wr * tau_wr) * w_true`. -/
def PrecisionGatedBeliefResidSq
    (tau_prior g_av tau_av g_wr tau_wr w_prior z_av z_wr w_true : Int) : Int :=
  let tot_prec := tau_prior + g_av * tau_av + g_wr * tau_wr
  let num := tau_prior * w_prior + g_av * tau_av * z_av + g_wr * tau_wr * z_wr
  let diff := num - tot_prec * w_true
  diff * diff

/-- Channel-wise affine photometric shift `x' = a_gain * x + b_off` (modeling simultaneous
    multiplicative lighting tint `a_gain > 0` and additive dark-pixel glare offset `b_off != 0`). -/
def AffinePixelShift (a_gain b_off x : Int) : Int :=
  a_gain * x + b_off

/-- Static Clean-background template subtraction `x'_obs - x_clean_bg` on a background pixel. -/
def StaticTemplateBgErrSq (a_gain b_off x_bg : Int) : Int :=
  let diff := AffinePixelShift a_gain b_off x_bg - x_bg
  diff * diff

/-- Denominator-cleared (`N_win = 2`) spatially local center-surround response
    `2 * x_fg - (x_fg + x_bg) = x_fg - x_bg` (annihilating arbitrary additive offsets `b_off`). -/
def LocalCenterSurround2 (x_fg x_bg : Int) : Int :=
  2 * x_fg - (x_fg + x_bg)

/-- Theorem 20 (Unified `v1.8.0` Breakthrough: Voronoi-Subgoal-Routed 1-Step `PRAG`-Reflow,
    `DINOv2` Spatial-Spotlight Precision-Gated Belief Permanence, and Affine Local Contrast Invariance):
    (1) In any interlocking causal-latch task where terminal goal `s_goal = (0, q_target)` (`q_target != 0`)
        shares the initial relocked button state `s_0 = (0, 0)`, no single-step physical transition can
        bypass the lock (`DirectLockBypassPossible = false`), and any direct terminal-goal 1-step policy
        remains trapped at `(0, 0)` with strictly positive error `q_target^2 > 0`; whereas Voronoi-subgoal-routed
        1-step `PRAG`-Reflow (`b_open != 0`) reaches exact `s_goal = (0, q_target)` (`0` error) across arbitrary
        time-varying `ker W_H` clutter `(z_bg0, z_bg1, z_bg2, z_bg_goal)` at `1 < K_ode * N_cand` evaluations/step.
    (2) Across permuted 2-object scenes `A = [t_bread, t_can]` and `B = [t_can, t_bread]` (`L_slot != 0`),
        global patch-mean pooling (`DINO-WM`) produces identical embeddings on A and B, forcing EVERY
        single-output policy action `a_global` to incur strictly positive localization regret `>= 2 * L_slot^2 > 0`,
        and unweighted dual-camera concatenation incurs strictly positive error `(w_av * (z_dead - w_true))^2 > 0`
        during camera blackout; whereas semantic keypoint-spotlight readout achieves `0` localization regret on
        both scenes and precision-gated `KalmanWorldBeliefFilter` achieves exact `0` belief residual under BOTH
        single-camera blackout (`g_av = 0`) and 100% dual-camera blackout (`g_av = 0, g_wr = 0, tau_prior > 0`).
    (3) Under arbitrary channel-wise affine photometric shifts `x' = a_gain * x + b_off` (`0 < a_gain`, `b_off != 0`),
        static Clean-template subtraction incurs strictly positive false-background error `b_off^2 > 0` even at
        unit gain (`a_gain = 1`), whereas `LocalCenterSurround2` annihilates `b_off` identically
        (`LocalCenterSurround2 (a*x_fg + b) (a*x_bg + b) = a * LocalCenterSurround2 x_fg x_bg`), outputs exact `0`
        on both shifted uniform backgrounds and dead blackout frames, and strictly preserves non-zero edge contrast
        whenever `x_fg != x_bg`. -/
abbrev Theorem20HierarchicalReflowDinoBeliefAndAffineRetinaStatement : Prop :=
  ∀ (K_b K_q q_target b_open u_btn u_drw : Int)
    (z_bg0 z_bg1 z_bg2 z_bg_goal K_ode N_cand : Int)
    (t_bread t_can L_slot a_global : Int)
    (tau_prior tau_av tau_wr w_av w_wr w_true z_dead_av z_dead_wr : Int)
    (a_gain b_off x_fg x_bg x_dead : Int),
    q_target ≠ 0 →
    b_open ≠ 0 →
    2 ≤ K_ode →
    1 ≤ N_cand →
    L_slot ≠ 0 →
    0 < tau_prior →
    0 < tau_wr →
    w_av ≠ 0 →
    z_dead_av ≠ w_true →
    0 < a_gain →
    b_off ≠ 0 →
    x_fg ≠ x_bg →
    let s0 : LatchDrawerState := { b := 0, q := 0 }
    let s_goal : LatchDrawerState := { b := 0, q := q_target }
    -- (1a) Uncrossed physical lock barrier: zero single-step transitions from (0,0) to (0,q_target)
    DirectLockBypassPossible q_target u_btn u_drw = false ∧
    -- (1b) Direct terminal-goal 1-step policy stays trapped at (0,0) with positive error q_target^2 > 0
    RolloutDirectTerminal3 K_b K_q s0 s_goal = s0 ∧
    LatchDrawerErrSq (RolloutDirectTerminal3 K_b K_q s0 s_goal) s_goal = q_target * q_target ∧
    0 < LatchDrawerErrSq (RolloutDirectTerminal3 K_b K_q s0 s_goal) s_goal ∧
    -- (1c) Voronoi-subgoal-routed 1-step PRAG-Reflow solves unlock -> open -> relock with 0 error in O(1) evals
    RolloutVoronoiReflow3 b_open s0 s_goal z_bg0 z_bg1 z_bg2 z_bg_goal = s_goal ∧
    LatchDrawerErrSq (RolloutVoronoiReflow3 b_open s0 s_goal z_bg0 z_bg1 z_bg2 z_bg_goal) s_goal = 0 ∧
    1 < K_ode * N_cand ∧
    -- (2a) Global patch-mean pooling aliases [t_bread, t_can] == [t_can, t_bread], forcing regret >= 2*L_slot^2 > 0
    GlobalPatchSumPool2 t_bread t_can = GlobalPatchSumPool2 t_can t_bread ∧
    2 * (L_slot * L_slot) ≤ TwoSceneObjectRegretSq a_global a_global L_slot ∧
    0 < TwoSceneObjectRegretSq a_global a_global L_slot ∧
    -- (2b) Keypoint-spotlight readout separates swapped object slots with exact 0 localization regret
    SpotlightKeypointCoord2 1 0 L_slot = -L_slot ∧
    SpotlightKeypointCoord2 0 1 L_slot = L_slot ∧
    TwoSceneObjectRegretSq (SpotlightKeypointCoord2 1 0 L_slot) (SpotlightKeypointCoord2 0 1 L_slot) L_slot = 0 ∧
    -- (2c) Unweighted concat collapses under blackout (> 0 error), while precision-gated belief has 0 error
    --      under BOTH single-camera blackout (g_av = 0, g_wr = 1) and 100% dual-camera blackout (g_av = 0, g_wr = 0)
    0 < UnweightedDualCamErrSq w_av w_wr z_dead_av w_true w_true ∧
    PrecisionGatedBeliefResidSq tau_prior 0 tau_av 1 tau_wr w_true z_dead_av w_true w_true = 0 ∧
    PrecisionGatedBeliefResidSq tau_prior 0 tau_av 0 tau_wr w_true z_dead_av z_dead_wr w_true = 0 ∧
    0 < tau_prior + 0 * tau_av + 1 * tau_wr ∧
    0 < tau_prior + 0 * tau_av + 0 * tau_wr ∧
    -- (3) Affine local center-surround annihilates additive offset b_off != 0 while static template incurs b_off^2 > 0
    StaticTemplateBgErrSq 1 b_off x_bg = b_off * b_off ∧
    0 < StaticTemplateBgErrSq 1 b_off x_bg ∧
    LocalCenterSurround2 (AffinePixelShift a_gain b_off x_fg) (AffinePixelShift a_gain b_off x_bg) =
      a_gain * LocalCenterSurround2 x_fg x_bg ∧
    LocalCenterSurround2 (AffinePixelShift a_gain b_off x_bg) (AffinePixelShift a_gain b_off x_bg) = 0 ∧
    LocalCenterSurround2 x_dead x_dead = 0 ∧
    LocalCenterSurround2 (AffinePixelShift a_gain b_off x_fg) (AffinePixelShift a_gain b_off x_bg) ≠ 0
