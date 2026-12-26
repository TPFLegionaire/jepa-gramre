import HierarchicalReflowDinoBeliefStatement

/-
  Formal Problem Statement for v1.9.0 / LeRobot v0.9.0:
    Theorem 21: (1) Open-Loop Timed Subgoal Cutoff & Odd-Step Unverified Branch Jitter vs.
                    Closed-Loop Mechanism-Progress Subgoal Routing, Bifurcation-Gated Consensus Reflow,
                    and 2-Step Midpoint Rotary-Latch Unlatch-Then-Pull Execution,
                (2) First-Order SpatialSoftmax Centroid Rotary Aliasing vs. Centered Second-Order
                    Spatial Orientation Moments (`VarX`, `VarY`, `CovXY`),
                (3) Step-Invariant Chunk Bottleneck & Clean-Frame Kalman Prior Phase-Lag vs.
                    Per-Step Query Cross-Attention Chunk Decoding & Live-Passthrough Precision-Gated
                    Stereo Belief Permanence.
-/

/-- Open-loop wall-clock step-cutoff subgoal router: stops Voronoi guidance once step index `t >= T_cut`
    regardless of whether intermediate lock/button stages completed (`OGBench visual-scene-v0` failure mode). -/
def OpenLoopTimedSubgoal21
    (T_cut t b_open : Int)
    (s_obs s_goal_obs : LatchDrawerState)
    (z_tv z_tv_goal : Int) : LatchDrawerState :=
  let g := ProjectLatchWorld20 s_goal_obs z_tv_goal
  cond (decide (t < T_cut))
    (SelectVoronoiSubgoal20 b_open s_obs s_goal_obs z_tv z_tv_goal)
    g

/-- Closed-loop mechanism-progress subgoal router: depends solely on active-mechanism projection
    `ProjectLatchWorld20` (where animated Corner-TV `z_tv in ker(U_mech^T)` vanishes identically),
    remaining invariant to arbitrary distractor-induced step delay `t_lag`. -/
def ClosedLoopMechSubgoal21
    (b_open _t_lag : Int)
    (s_obs s_goal_obs : LatchDrawerState)
    (z_tv z_tv_goal : Int) : LatchDrawerState :=
  SelectVoronoiSubgoal20 b_open s_obs s_goal_obs z_tv z_tv_goal

/-- Two-step unimodal tracking error when alternating every odd step onto an unverified secondary
    anchor `a_alt` (`call_idx % 2 == 1`) instead of executing the verified consensus action `a_star`. -/
def OddStepAlternatingErrSq21 (a_star a_alt : Int) : Int :=
  let d0 := a_star - a_star
  let d1 := a_alt - a_star
  d0 * d0 + d1 * d1

/-- Bifurcation-gated consensus Reflow selector: executes consensus primary anchor `a_cons` on all
    unimodal steps (`is_bif = false`) and commits to `PRAG`-selected branch `a_prag` on bifurcations. -/
def BifurcationGatedConsensusAct21 (is_bif : Bool) (a_cons a_prag : Int) : Int :=
  cond is_bif a_prag a_cons

/-- Two-step unimodal tracking error of bifurcation-gated consensus Reflow (`is_bif = false`). -/
def BifurcationGatedUnimodalErrSq21 (a_star a_prag : Int) : Int :=
  let a0 := BifurcationGatedConsensusAct21 false a_star a_prag
  let a1 := BifurcationGatedConsensusAct21 false a_star a_prag
  (a0 - a_star) * (a0 - a_star) + (a1 - a_star) * (a1 - a_star)

/-- Rotary-latched door transition (`LIBERO Causal Door`): handle angle updates by `u_rot`, while door
    opening `d` advances by `u_pull` ONLY if `theta_curr == theta_open` at the start of the step. -/
def StepRotaryLatchDoor21 (theta_open theta_curr d_curr u_rot u_pull : Int) : Int × Int :=
  (theta_curr + u_rot, cond (decide (theta_curr = theta_open)) (d_curr + u_pull) d_curr)

/-- Single 1-step linear chord executing twist `theta_open` and pull `d_target` simultaneously from `(0, 0)`. -/
def OneStepLinearChordDoor21 (theta_open d_target : Int) : Int × Int :=
  StepRotaryLatchDoor21 theta_open 0 0 theta_open d_target

/-- 2-step midpoint Reflow executing rotary unlatch `(theta_open, 0)` on half-step 1 followed by
    midpoint-conditioned pull `(0, d_target)` on half-step 2. -/
def TwoStepMidpointDoor21 (theta_open d_target : Int) : Int × Int :=
  let mid := StepRotaryLatchDoor21 theta_open 0 0 theta_open 0
  StepRotaryLatchDoor21 theta_open mid.1 mid.2 0 d_target

/-- Squared door-opening tracking error `(theta - theta_open)^2 + (d - d_target)^2`. -/
def DoorOpenErrSq21 (state : Int × Int) (theta_open d_target : Int) : Int :=
  let dt := state.1 - theta_open
  let dd := state.2 - d_target
  dt * dt + dd * dd

/-- Denominator-cleared (`N_fg = 2`) first-order `SpatialSoftmax` centroid `(x0 + x1, y0 + y1)`
    for a symmetric 2-patch foreground object under equal foreground weights. -/
def Centroid2Sum21 (x0 y0 x1 y1 : Int) : Int × Int :=
  (x0 + x1, y0 + y1)

/-- Denominator-cleared (`4 * VarX, 4 * VarY, 4 * CovXY`) centered second-order spatial orientation
    moments `((x0 - x1)^2, (y0 - y1)^2, (x0 - x1)*(y0 - y1))` of a 2-patch foreground attention map. -/
def CenteredMoments4x21 (x0 y0 x1 y1 : Int) : Int × Int × Int :=
  let dx := x0 - x1
  let dy := y0 - y1
  (dx * dx, dy * dy, dx * dy)

/-- Combined squared rotary-action regret when one aliased centroid representation must serve two
    orientations requiring opposite rotary torques `+u_rot` and `-u_rot`. -/
def OppositeTorqueRegretSq21 (u_pred u_rot : Int) : Int :=
  (u_pred - u_rot) * (u_pred - u_rot) + (u_pred - (-u_rot)) * (u_pred - (-u_rot))

/-- Squared 2-step trajectory error of a step-invariant pooled chunk prediction `(a_const, a_const)`
    against a two-phase kinematic target `(a_reach, a_grasp)`. -/
def StepInvariantChunkErrSq21 (a_const a_reach a_grasp : Int) : Int :=
  (a_const - a_reach) * (a_const - a_reach) + (a_const - a_grasp) * (a_const - a_grasp)

/-- Per-step query cross-attention action-chunk decoder attending to phase-specific tokens `(tok_reach, tok_grasp)`
    with step-0 query weights `(w00, w01)` and step-1 query weights `(w10, w11)`. -/
def CrossAttnTwoStepChunk21 (w00 w01 w10 w11 tok_reach tok_grasp : Int) : Int × Int :=
  (w00 * tok_reach + w01 * tok_grasp, w10 * tok_reach + w11 * tok_grasp)

/-- Squared 2-step trajectory error of `CrossAttnTwoStepChunk21`. -/
def CrossAttnChunkErrSq21 (pred : Int × Int) (a_reach a_grasp : Int) : Int :=
  (pred.1 - a_reach) * (pred.1 - a_reach) + (pred.2 - a_grasp) * (pred.2 - a_grasp)

/-- Always-blended Kalman belief residual on a 100%-live frame (`g_up = 1, g_side = 1`) when the
    1-step predictor prior `z_lag` lags behind the true fast-moving state `z_true` (`SO-101` 30 Hz swing). -/
def AlwaysBlendedLiveLagResidSq21 (tau_prior tau_up tau_side z_lag z_true : Int) : Int :=
  PrecisionGatedBeliefResidSq tau_prior 1 tau_up 1 tau_side z_lag z_true z_true z_true

/-- Live-passthrough precision-gated stereo belief residual: trusts live stereo observation (`0` lag)
    whenever `g_thresh <= g_up` and `g_thresh <= g_side`, and falls back seamlessly to precision-gated
    Kalman belief inertia whenever any camera degrades or blacks out (`g_cam < g_thresh`). -/
def LivePassthroughStereoBeliefResidSq21
    (g_thresh g_up g_side tau_prior tau_up tau_side w_prior z_up z_side w_true : Int) : Int :=
  let both_live := decide (g_thresh ≤ g_up) && decide (g_thresh ≤ g_side)
  cond both_live
    ((z_up - w_true) * (z_up - w_true) + (z_side - w_true) * (z_side - w_true))
    (PrecisionGatedBeliefResidSq tau_prior g_up tau_up g_side tau_side w_prior z_up z_side w_true)

/-- Theorem 21 (`v1.9.0` / `LeRobot v0.9.0` Column-Sweep Theorem: Closed-Loop Mechanism-Progress
    Consensus Reflow, Second-Order Spatial Orientation Moments & Cross-Attention Live-Passthrough Stereo Chunking):
    (1) Under distractor-induced latency `T_cut <= t_lag`, an open-loop step-cutoff router snaps prematurely
        to `s_goal = (0, q_target)` (`q_target != 0`) and remains trapped at `(0, 0)` with error `q_target^2 > 0`,
        while odd-step unverified anchor alternation incurs unimodal jitter `(a_alt - a_star)^2 > 0` (`a_alt != a_star`)
        and a 1-step linear chord on a rotary-latched door (`theta_open != 0, d_target != 0`) leaves the door shut
        with error `d_target^2 > 0`; whereas closed-loop mechanism-progress routing (`ClosedLoopMechSubgoal21`),
        bifurcation-gated consensus Reflow (`BifurcationGatedConsensusAct21`), and 2-step midpoint Reflow
        (`TwoStepMidpointDoor21`) achieve exact `0` terminal error, `0` unimodal jitter (while breaking `(+a*, -a*)`
        dead-zones), and `0` rotary-latch pull error across arbitrary `z_tv`.
    (2) Across `0 deg`, `90 deg`, `+45 deg`, and `-45 deg` symmetric 2-patch handle orientations (`L_h != 0`),
        first-order `SpatialSoftmax` centroids collapse identically to `(0, 0)`, forcing any centroid-only policy
        `u_cent` to incur opposite-torque regret `>= 2 * u_rot^2 > 0` (`u_rot != 0`); whereas centered second-order
        spatial moments `CenteredMoments4x21` uniquely separate all four orientations across all 6 pairs.
    (3) For any two-phase action chunk `a_reach != a_grasp`, any step-invariant pooled attention (`w_p0, w_p1`) or
        constant readout `a_const` incurs strictly positive error `> 0` while per-step query cross-attention
        `CrossAttnTwoStepChunk21 1 0 0 1` achieves exact `0` error; and on fast 30 Hz studio trajectories
        (`z_lag != w_true, tau_prior > 0, tau_side > 0`), always-blended belief incurs strictly positive
        clean-frame lag `(tau_prior * (z_lag - w_true))^2 > 0`, whereas `LivePassthroughStereoBeliefResidSq21`
        (`g_thresh = 1`) achieves exact `0` clean-frame lag on live dual-camera frames (`g_up = 1, g_side = 1`) AND
        exact `0` blackout residual with strictly positive posterior denominator precision under both single-camera
        (`g_up = 0, g_side = 1`) and dual-camera (`g_up = 0, g_side = 0`) blackouts. -/
abbrev Theorem21OrientationMomentsConsensusReflowAndCrossAttnStatement : Prop :=
  ∀ (T_cut t_lag b_open q_target z_tv0 z_tv1 z_tv2 z_tv_goal : Int)
    (a_star a_alt theta_open d_target : Int)
    (L_h u_cent u_rot : Int)
    (a_const w_p0 w_p1 a_reach a_grasp : Int)
    (tau_prior tau_up tau_side z_lag w_true z_dead_up z_dead_side : Int),
    T_cut ≤ t_lag →
    b_open ≠ 0 →
    q_target ≠ 0 →
    a_star ≠ 0 →
    a_alt ≠ a_star →
    theta_open ≠ 0 →
    d_target ≠ 0 →
    L_h ≠ 0 →
    u_rot ≠ 0 →
    a_reach ≠ a_grasp →
    0 < tau_prior →
    0 < tau_side →
    z_lag ≠ w_true →
    let s0 : LatchDrawerState := { b := 0, q := 0 }
    let s_goal : LatchDrawerState := { b := 0, q := q_target }
    let w_open_exp := OpenLoopTimedSubgoal21 T_cut t_lag b_open s0 s_goal z_tv0 z_tv_goal
    let a_open_exp := WaypointOneStepReflowAct s0 z_tv0 w_open_exp
    -- (1a) Open-loop timer expiration under distractor lag traps the locked mechanism (q_target^2 > 0),
    --      while closed-loop mechanism-progress routing is invariant to t_lag and z_tv and solves in 3 stages
    LatchDrawerErrSq (StepLatchDrawer s0 a_open_exp.1 a_open_exp.2) s_goal = q_target * q_target ∧
    0 < LatchDrawerErrSq (StepLatchDrawer s0 a_open_exp.1 a_open_exp.2) s_goal ∧
    ClosedLoopMechSubgoal21 b_open t_lag s0 s_goal z_tv0 z_tv_goal = { b := b_open, q := 0 } ∧
    LatchDrawerErrSq (RolloutVoronoiReflow3 b_open s0 s_goal z_tv0 z_tv1 z_tv2 z_tv_goal) s_goal = 0 ∧
    -- (1b) Odd-step unverified anchor alternation has jitter > 0, while bifurcation-gated consensus has 0 jitter & breaks dead-zones
    0 < OddStepAlternatingErrSq21 a_star a_alt ∧
    BifurcationGatedUnimodalErrSq21 a_star a_alt = 0 ∧
    BifurcationGatedConsensusAct21 true 0 a_star = a_star ∧
    BifurcationGatedConsensusAct21 true 0 a_star ≠ 0 ∧
    -- (1c) 1-step linear chord leaves rotary-latched door closed (d_target^2 > 0), while 2-step midpoint Reflow reaches 0 error
    DoorOpenErrSq21 (OneStepLinearChordDoor21 theta_open d_target) theta_open d_target = d_target * d_target ∧
    0 < DoorOpenErrSq21 (OneStepLinearChordDoor21 theta_open d_target) theta_open d_target ∧
    DoorOpenErrSq21 (TwoStepMidpointDoor21 theta_open d_target) theta_open d_target = 0 ∧
    -- (2a) First-order SpatialSoftmax centroid aliases 0 deg, 90 deg, +45 deg, and -45 deg identically to (0, 0), forcing regret >= 2*u_rot^2 > 0
    Centroid2Sum21 (-L_h) 0 L_h 0 = (0, 0) ∧
    Centroid2Sum21 0 (-L_h) 0 L_h = (0, 0) ∧
    Centroid2Sum21 (-L_h) (-L_h) L_h L_h = (0, 0) ∧
    Centroid2Sum21 (-L_h) L_h L_h (-L_h) = (0, 0) ∧
    2 * (u_rot * u_rot) ≤ OppositeTorqueRegretSq21 u_cent u_rot ∧
    0 < OppositeTorqueRegretSq21 u_cent u_rot ∧
    -- (2b) Centered second-order spatial moments uniquely separate all 6 pairs of {0, 90, +45, -45 deg} handle orientations
    CenteredMoments4x21 (-L_h) 0 L_h 0 ≠ CenteredMoments4x21 0 (-L_h) 0 L_h ∧
    CenteredMoments4x21 (-L_h) (-L_h) L_h L_h ≠ CenteredMoments4x21 (-L_h) L_h L_h (-L_h) ∧
    CenteredMoments4x21 (-L_h) 0 L_h 0 ≠ CenteredMoments4x21 (-L_h) (-L_h) L_h L_h ∧
    CenteredMoments4x21 (-L_h) 0 L_h 0 ≠ CenteredMoments4x21 (-L_h) L_h L_h (-L_h) ∧
    CenteredMoments4x21 0 (-L_h) 0 L_h ≠ CenteredMoments4x21 (-L_h) (-L_h) L_h L_h ∧
    CenteredMoments4x21 0 (-L_h) 0 L_h ≠ CenteredMoments4x21 (-L_h) L_h L_h (-L_h) ∧
    -- (3a) Step-invariant pooled chunk / pooled attention has error > 0 on multi-phase reach != grasp, while query cross-attention has 0 error
    0 < StepInvariantChunkErrSq21 a_const a_reach a_grasp ∧
    0 < CrossAttnChunkErrSq21 (CrossAttnTwoStepChunk21 w_p0 w_p1 w_p0 w_p1 a_reach a_grasp) a_reach a_grasp ∧
    CrossAttnChunkErrSq21 (CrossAttnTwoStepChunk21 1 0 0 1 a_reach a_grasp) a_reach a_grasp = 0 ∧
    -- (3b) Always-blended belief incurs clean-frame prior lag > 0, while live-passthrough stereo belief has 0 clean lag AND 0 blackout error with positive denominator precision
    0 < AlwaysBlendedLiveLagResidSq21 tau_prior tau_up tau_side z_lag w_true ∧
    LivePassthroughStereoBeliefResidSq21 1 1 1 tau_prior tau_up tau_side z_lag w_true w_true w_true = 0 ∧
    0 < tau_prior + 0 * tau_up + 1 * tau_side ∧
    LivePassthroughStereoBeliefResidSq21 1 0 1 tau_prior tau_up tau_side w_true z_dead_up w_true w_true = 0 ∧
    0 < tau_prior + 0 * tau_up + 0 * tau_side ∧
    LivePassthroughStereoBeliefResidSq21 1 0 0 tau_prior tau_up tau_side w_true z_dead_up z_dead_side w_true = 0
