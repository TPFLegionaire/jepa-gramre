/-
  Formal Problem Statement for v1.7.0 / LeRobot v0.7.0 / LatentLab v22:
    Theorem 19: (1) Autoregressive Action-History Causal Confusion under SE(3) Perturbations &
                    Phase Switches vs. Markovian `U_world` Zero-Regret Policy,
                (2) 8-Point Hadamard Proof of Naive Linear-Residual False Quenching on Bilinear
                    Contact/Latch Modes (`s * a`) vs. Contact-Guarded Selective Nullspace Quenching,
                (3) 1-Step `PRAG`-Selected Reflow Distillation Eliminating Symmetric Midpoint
                    Collapse and `K_ode * N_cand` Inference Overhead in `U_world`.
-/

/-- Orthogonal projection onto `U_world`, annihilating `ker W_H \cap ker O_H` clutter `z_bg`. -/
def WorldSubspaceProj19 (z_w _z_bg : Int) : Int :=
  z_w

/-- Denominator-cleared (`scale > 0`) autoregressive policy blending `U_world` state feedback
    `K_pol * w` with previous action chunk `a_prev` at weight `gamma` (`0 < gamma <= scale`). -/
def AutoregHistoryPolicyPred (scale gamma K_pol w a_prev : Int) : Int :=
  (scale - gamma) * (K_pol * w) + gamma * a_prev

/-- Quadratic action-tracking error against denominator-cleared optimal command `scale * (K_pol * w)`. -/
def AutoregActionErrSq (scale gamma K_pol w a_prev : Int) : Int :=
  let pred := AutoregHistoryPolicyPred scale gamma K_pol w a_prev
  let opt := scale * (K_pol * w)
  (pred - opt) * (pred - opt)

/-- Markovian `U_world`-projected policy (`gamma = 0`), invariant to `a_prev` and `z_bg`. -/
def MarkovWorldPolicyPred (scale K_pol z_w z_bg : Int) : Int :=
  scale * (K_pol * WorldSubspaceProj19 z_w z_bg)

/-- Quadratic action-tracking error of the Markovian `U_world` policy. -/
def MarkovWorldActionErrSq (scale K_pol z_w z_bg : Int) : Int :=
  let pred := MarkovWorldPolicyPred scale K_pol z_w z_bg
  let opt := scale * (K_pol * z_w)
  (pred - opt) * (pred - opt)

/-- An 8-sample transition batch over `(s_arm, a_act, tv_phase) in {+1, -1}^3` ordered as:
    `0:(+1,+1,+1), 1:(+1,+1,-1), 2:(+1,-1,+1), 3:(+1,-1,-1),`
    `4:(-1,+1,+1), 5:(-1,+1,-1), 6:(-1,-1,+1), 7:(-1,-1,-1)`. -/
structure Batch8 where
  v0 : Int
  v1 : Int
  v2 : Int
  v3 : Int
  v4 : Int
  v5 : Int
  v6 : Int
  v7 : Int

/-- Bilinear contact / door-latch / SE(3) impulse mode `dq = kappa * s_arm * a_act`. -/
def BilinearContactMode8 (kappa : Int) : Batch8 :=
  { v0 := kappa, v1 := kappa, v2 := -kappa, v3 := -kappa,
    v4 := -kappa, v5 := -kappa, v6 := kappa, v7 := kappa }

/-- Independent animated background / Noisy-TV distractor mode `dq = d_tv * tv_phase`. -/
def IndependentDistractorMode8 (d_tv : Int) : Batch8 :=
  { v0 := d_tv, v1 := -d_tv, v2 := d_tv, v3 := -d_tv,
    v4 := d_tv, v5 := -d_tv, v6 := d_tv, v7 := -d_tv }

/-- Total 8-sample squared energy `\sum_i v_i^2`. -/
def TotalEnergy8 (b : Batch8) : Int :=
  b.v0 * b.v0 + b.v1 * b.v1 + b.v2 * b.v2 + b.v3 * b.v3 +
  b.v4 * b.v4 + b.v5 * b.v5 + b.v6 * b.v6 + b.v7 * b.v7

/-- Global linear cross-correlation with arm state `s_arm in (+1,+1,+1,+1,-1,-1,-1,-1)`. -/
def LinearArmCorr8 (b : Batch8) : Int :=
  b.v0 + b.v1 + b.v2 + b.v3 - b.v4 - b.v5 - b.v6 - b.v7

/-- Global linear cross-correlation with motor action `a_act in (+1,+1,-1,-1,+1,+1,-1,-1)`. -/
def LinearActCorr8 (b : Batch8) : Int :=
  b.v0 + b.v1 - b.v2 - b.v3 + b.v4 + b.v5 - b.v6 - b.v7

/-- Bilinear contact-impulse cross-correlation with `s_arm * a_act in (+1,+1,-1,-1,-1,-1,+1,+1)`. -/
def ContactBilinearCorr8 (b : Batch8) : Int :=
  b.v0 + b.v1 - b.v2 - b.v3 - b.v4 - b.v5 + b.v6 + b.v7

/-- Combined linear `(s_arm, a_act)` explained correlation score `corr_s^2 + corr_a^2`. -/
def GlobalLinearScoreSq8 (b : Batch8) : Int :=
  let cs := LinearArmCorr8 b
  let ca := LinearActCorr8 b
  cs * cs + ca * ca

/-- Combined linear + bilinear contact-transitive correlation score `corr_s^2 + corr_a^2 + corr_{s*a}^2`. -/
def ContactGuardedScoreSq8 (b : Batch8) : Int :=
  let c_ctc := ContactBilinearCorr8 b
  GlobalLinearScoreSq8 b + c_ctc * c_ctc

/-- Naive linear-only nullspace quencher: quenches any non-zero-energy mode whose global linear
    `(s_arm, a_act)` score fails to exceed `tau_lin`. -/
def NaiveLinearQuench8 (b : Batch8) (tau_lin : Int) : Bool :=
  decide (0 < TotalEnergy8 b ∧ GlobalLinearScoreSq8 b ≤ tau_lin)

/-- Contact-guarded selective nullspace quencher: quenches a non-zero-energy mode iff BOTH its
    global linear score AND its bilinear contact-interaction score stay at or below `tau_joint`. -/
def SelectiveContactQuench8 (b : Batch8) (tau_joint : Int) : Bool :=
  decide (0 < TotalEnergy8 b ∧ ContactGuardedScoreSq8 b ≤ tau_joint)

/-- Unsteered 2-branch midpoint average `(a_pos + a_neg) / 2` for symmetric antipodal branches `(+a_mag, -a_mag)`
    is `0`, incurring squared error `(0 - a_mag)^2` against the unique PRAG-consistent branch `+a_mag`. -/
def UnsteeredMidpointErrSq (a_mag : Int) : Int :=
  (0 - a_mag) * (0 - a_mag)

/-- `PRAG` forward-inverse cycle-consistency teacher selection over two candidate flow branches. -/
def PragSelectedTeacher (a_cand1 a_cand2 cost1 cost2 : Int) : Int :=
  if cost1 ≤ cost2 then a_cand1 else a_cand2

/-- 1-step distilled Reflow student `K_stu * P_world(z_w, z_bg) + b_stu` operating strictly inside `U_world`. -/
def OneStepPragReflowPred (K_stu b_stu z_w z_bg : Int) : Int :=
  K_stu * WorldSubspaceProj19 z_w z_bg + b_stu

/-- Ambient 1-step distilled student `K_stu * z_w + K_bg * z_bg + b_stu` without `U_world` projection. -/
def AmbientOneStepReflowPred (K_stu K_bg b_stu z_w z_bg : Int) : Int :=
  K_stu * z_w + K_bg * z_bg + b_stu

/-- Squared distillation error of `U_world` 1-step Reflow against optimal branch `a_opt`. -/
def OneStepReflowErrSq (K_stu b_stu a_opt z_w z_bg : Int) : Int :=
  let pred := OneStepPragReflowPred K_stu b_stu z_w z_bg
  (pred - a_opt) * (pred - a_opt)

/-- Squared distillation error of unprojected Ambient 1-step Reflow under background shift `z_bg`. -/
def AmbientOneStepReflowErrSq (K_stu K_bg b_stu a_opt z_w z_bg : Int) : Int :=
  let pred := AmbientOneStepReflowPred K_stu K_bg b_stu z_w z_bg
  (pred - a_opt) * (pred - a_opt)

/-- Theorem 19 (Autoregressive Causal-Confusion Elimination, Contact-Guarded Selective Quenching,
    and 1-Step `PRAG`-Selected Reflow Distillation):
    (1) An autoregressive action-history policy (`0 < gamma`) achieves `0` error on smooth steady-state
        trajectories (`a_prev = K_pol * w_steady`), yet incurs strictly positive error
        `gamma^2 * (a_prev - K_pol * w_switch)^2 > 0` on every `SE(3)` perturbation or latch phase
        switch (`K_pol * w_switch != a_prev`), whereas the Markovian `U_world` policy achieves exact
        `0` error under arbitrary background shifts `z_bg`.
    (2) Across the 8-point Hadamard transition design, a bilinear contact/latch mode `dq = kappa * s * a`
        (`kappa != 0`) has exact `0` global linear `(s, a)` correlation and is falsely quenched by
        naive linear-residual pruning (`NaiveLinearQuench8 = true`), whereas Contact-Guarded Selective
        Quenching preserves the contact mode (`SelectiveContactQuench8 = false`, score `64 * kappa^2 > tau_joint`)
        while quenching independent animated distractors `dq = d_tv * p` (`SelectiveContactQuench8 = true`).
    (3) Across symmetric antipodal flow branches `(+a_mag, -a_mag)` (`a_mag != 0`) where `PRAG` cycle
        cost uniquely identifies `+a_mag` (`0 < c_mismatch`), unsteered mean regression collapses to `0`
        with strictly positive error `a_mag^2 > 0`, whereas 1-step `PRAG`-selected Reflow distillation
        achieves exact `0` error across all `z_bg` in `1 < K_ode * N_cand` network evaluations. -/
abbrev Theorem19CausalMarkovContactQuenchAndPragReflowStatement : Prop :=
  ∀ (scale gamma K_pol w_steady w_switch a_prev z_bg : Int)
    (kappa d_tv tau_joint : Int)
    (a_mag c_mismatch K_stu K_bg b_stu K_ode N_cand : Int),
    0 < gamma →
    gamma ≤ scale →
    K_pol * w_switch ≠ a_prev →
    kappa ≠ 0 →
    d_tv ≠ 0 →
    0 ≤ tau_joint →
    tau_joint < 64 * (kappa * kappa) →
    a_mag ≠ 0 →
    0 < c_mismatch →
    K_stu * w_switch + b_stu = PragSelectedTeacher a_mag (-a_mag) 0 c_mismatch →
    K_bg ≠ 0 →
    z_bg ≠ 0 →
    2 ≤ K_ode →
    1 ≤ N_cand →
    -- (1a) Valid convex history blend (0 < scale, 0 <= scale - gamma) & steady-state zero-error illusion
    0 < scale ∧
    0 ≤ scale - gamma ∧
    AutoregActionErrSq scale gamma K_pol w_steady (K_pol * w_steady) = 0 ∧
    -- (1b) Exact positive phase-switch / SE(3)-perturbation regret of autoregressive conditioning
    AutoregActionErrSq scale gamma K_pol w_switch a_prev =
      (gamma * (a_prev - K_pol * w_switch)) * (gamma * (a_prev - K_pol * w_switch)) ∧
    0 < AutoregActionErrSq scale gamma K_pol w_switch a_prev ∧
    -- (1c) Exact zero regret and strict dominance of Markovian U_world policy across all z_bg
    MarkovWorldActionErrSq scale K_pol w_switch z_bg = 0 ∧
    MarkovWorldActionErrSq scale K_pol w_switch z_bg <
      AutoregActionErrSq scale gamma K_pol w_switch a_prev ∧
    -- (2a) Bilinear contact/latch mode has 0 global linear correlation -> falsely quenched by naive linear rule
    GlobalLinearScoreSq8 (BilinearContactMode8 kappa) = 0 ∧
    NaiveLinearQuench8 (BilinearContactMode8 kappa) tau_joint = true ∧
    -- (2b) Contact-guarded score rescues bilinear contact mode (64 * kappa^2) while quenching independent TV distractor
    ContactGuardedScoreSq8 (BilinearContactMode8 kappa) = 64 * (kappa * kappa) ∧
    SelectiveContactQuench8 (BilinearContactMode8 kappa) tau_joint = false ∧
    ContactGuardedScoreSq8 (IndependentDistractorMode8 d_tv) = 0 ∧
    SelectiveContactQuench8 (IndependentDistractorMode8 d_tv) tau_joint = true ∧
    -- (3) 1-step PRAG-selected U_world Reflow avoids midpoint collapse & ambient z_bg shift in 1 < K_ode * N_cand steps
    0 < UnsteeredMidpointErrSq a_mag ∧
    PragSelectedTeacher a_mag (-a_mag) 0 c_mismatch = a_mag ∧
    OneStepReflowErrSq K_stu b_stu a_mag w_switch z_bg = 0 ∧
    0 < AmbientOneStepReflowErrSq K_stu K_bg b_stu a_mag w_switch z_bg ∧
    1 < K_ode * N_cand
