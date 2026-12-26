import OrientationMomentsConsensusReflowAndCrossAttnStatement
import HierarchicalReflowDinoBeliefProof

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 21
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_nonneg_t21 (z : Int) : 0 ≤ z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    omega
  · subst heq
    decide
  · have hmul : 0 < z * z := Int.mul_pos hgt hgt
    omega

private theorem sq_pos_of_ne_zero_t21 {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    exact hmul
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

private theorem opposite_torque_regret_lb_t21 (u_cent u_rot : Int) :
    2 * (u_rot * u_rot) ≤ OppositeTorqueRegretSq21 u_cent u_rot := by
  unfold OppositeTorqueRegretSq21
  have hexp :
      (u_cent - u_rot) * (u_cent - u_rot) + (u_cent - -u_rot) * (u_cent - -u_rot) =
        2 * (u_cent * u_cent) + 2 * (u_rot * u_rot) := by
    have h1 : u_cent - -u_rot = u_cent + u_rot := by omega
    rw [h1]
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.add_mul, Int.mul_add, Int.mul_add]
    have hcomm : u_cent * u_rot = u_rot * u_cent := Int.mul_comm u_cent u_rot
    rw [hcomm]
    omega
  rw [hexp]
  have hu2 : 0 ≤ u_cent * u_cent := sq_nonneg_t21 u_cent
  omega

private theorem step_invariant_chunk_pos_t21 {a_reach a_grasp : Int} (a_const : Int) (hne : a_reach ≠ a_grasp) :
    0 < StepInvariantChunkErrSq21 a_const a_reach a_grasp := by
  unfold StepInvariantChunkErrSq21
  by_cases hcr : a_const = a_reach
  · subst hcr
    have hdiff : a_const - a_grasp ≠ 0 := by omega
    have hpos : 0 < (a_const - a_grasp) * (a_const - a_grasp) := sq_pos_of_ne_zero_t21 hdiff
    have h0 : (a_const - a_const) * (a_const - a_const) = 0 := by
      have hz : a_const - a_const = 0 := by omega
      rw [hz]
      decide
    omega
  · have hdiff : a_const - a_reach ≠ 0 := by omega
    have hpos : 0 < (a_const - a_reach) * (a_const - a_reach) := sq_pos_of_ne_zero_t21 hdiff
    have hnonneg : 0 ≤ (a_const - a_grasp) * (a_const - a_grasp) := sq_nonneg_t21 (a_const - a_grasp)
    omega

private theorem voronoi_3stage_zero_err_t21
    {b_open q_target : Int}
    (hb : b_open ≠ 0)
    (hq : q_target ≠ 0)
    (z_tv0 z_tv1 z_tv2 z_tv_goal : Int) :
    LatchDrawerErrSq
      (RolloutVoronoiReflow3 b_open { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv1 z_tv2 z_tv_goal)
      { b := 0, q := q_target } = 0 := by
  have hb_zero_eq : decide ((0 : Int) = 0) = true := rfl
  have hq_neq : decide ((0 : Int) ≠ q_target) = true := decide_eq_true (Ne.symm hq)
  have hb_open_eq : decide (b_open = 0) = false := decide_eq_false hb
  have hq_self_neq : decide (q_target ≠ q_target) = false := decide_eq_false (fun h => h rfl)
  have h_w0 :
      SelectVoronoiSubgoal20 b_open { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv_goal =
        { b := b_open, q := 0 } := by
    unfold SelectVoronoiSubgoal20 ProjectLatchWorld20
    dsimp only
    rw [hb_zero_eq, hq_neq]
    rfl
  have h_s1 : StepLatchDrawer { b := 0, q := 0 } (b_open - 0) (0 - 0) = { b := b_open, q := 0 } := by
    unfold StepLatchDrawer
    dsimp only
    have hb1 : (0 : Int) + (b_open - 0) = b_open := by omega
    rw [hb1]
    rfl
  have h_w1 :
      SelectVoronoiSubgoal20 b_open { b := b_open, q := 0 } { b := 0, q := q_target } z_tv1 z_tv_goal =
        { b := b_open, q := q_target } := by
    unfold SelectVoronoiSubgoal20 ProjectLatchWorld20
    dsimp only
    rw [hb_open_eq, hq_neq]
    rfl
  have h_s2 :
      StepLatchDrawer { b := b_open, q := 0 } (b_open - b_open) (q_target - 0) =
        { b := b_open, q := q_target } := by
    unfold StepLatchDrawer
    dsimp only
    have hb2 : b_open + (b_open - b_open) = b_open := by omega
    have hq2 : (0 : Int) + (q_target - 0) = q_target := by omega
    rw [hb2, hb_open_eq, hq2]
    rfl
  have h_w2 :
      SelectVoronoiSubgoal20 b_open { b := b_open, q := q_target } { b := 0, q := q_target } z_tv2 z_tv_goal =
        { b := 0, q := q_target } := by
    unfold SelectVoronoiSubgoal20 ProjectLatchWorld20
    dsimp only
    rw [hb_open_eq, hq_self_neq]
    rfl
  have h_s3 :
      StepLatchDrawer { b := b_open, q := q_target } (0 - b_open) (q_target - q_target) =
        { b := 0, q := q_target } := by
    unfold StepLatchDrawer
    dsimp only
    have hb3 : b_open + (0 - b_open) = 0 := by omega
    have hq3 : q_target + (q_target - q_target) = q_target := by omega
    rw [hb3, hb_open_eq, hq3]
    rfl
  unfold RolloutVoronoiReflow3
  dsimp only
  rw [h_w0]
  dsimp only [WaypointOneStepReflowAct, ProjectLatchWorld20]
  rw [h_s1, h_w1]
  dsimp only [WaypointOneStepReflowAct, ProjectLatchWorld20]
  rw [h_s2, h_w2]
  dsimp only [WaypointOneStepReflowAct, ProjectLatchWorld20]
  rw [h_s3]
  unfold LatchDrawerErrSq
  dsimp only
  have hqq : q_target - q_target = 0 := by omega
  rw [hqq]
  decide

/-- Complete Machine-Checked Proof of Theorem 21. -/
theorem theorem21_orientation_moments_consensus_reflow_and_cross_attn_proof :
    Theorem21OrientationMomentsConsensusReflowAndCrossAttnStatement := by
  intro T_cut t_lag b_open q_target z_tv0 z_tv1 z_tv2 z_tv_goal
    a_star a_alt theta_open d_target
    L_h u_cent u_rot
    a_const w_p0 w_p1 a_reach a_grasp
    tau_prior tau_up tau_side z_lag w_true z_dead_up z_dead_side
    ht_lag hb_ne hq_ne hastar_ne haalt_ne htheta_ne hd_ne hL_ne hurot_ne hreach_ne htp_pos hts_pos hzlag_ne
  dsimp only
  -- (1a) Open-loop timer expired vs closed-loop mechanism-progress routing
  have h_nlt : decide (t_lag < T_cut) = false := decide_eq_false (by omega)
  have h_open_w :
      OpenLoopTimedSubgoal21 T_cut t_lag b_open { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv_goal =
        { b := 0, q := q_target } := by
    unfold OpenLoopTimedSubgoal21 ProjectLatchWorld20
    dsimp only
    rw [h_nlt]
    rfl
  have h_open_err :
      LatchDrawerErrSq
        (StepLatchDrawer { b := 0, q := 0 }
          (WaypointOneStepReflowAct { b := 0, q := 0 } z_tv0
            (OpenLoopTimedSubgoal21 T_cut t_lag b_open { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv_goal)).1
          (WaypointOneStepReflowAct { b := 0, q := 0 } z_tv0
            (OpenLoopTimedSubgoal21 T_cut t_lag b_open { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv_goal)).2)
        { b := 0, q := q_target } = q_target * q_target := by
    rw [h_open_w]
    unfold WaypointOneStepReflowAct ProjectLatchWorld20 StepLatchDrawer LatchDrawerErrSq
    have hd0 : decide ((0 : Int) = 0) = true := rfl
    rw [hd0]
    dsimp only [cond]
    have h0q : (0 - q_target) * (0 - q_target) = q_target * q_target := by
      have hm : 0 - q_target = -q_target := by omega
      rw [hm, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [h0q]
    omega
  have h_open_pos :
      0 <
        LatchDrawerErrSq
          (StepLatchDrawer { b := 0, q := 0 }
            (WaypointOneStepReflowAct { b := 0, q := 0 } z_tv0
              (OpenLoopTimedSubgoal21 T_cut t_lag b_open { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv_goal)).1
            (WaypointOneStepReflowAct { b := 0, q := 0 } z_tv0
              (OpenLoopTimedSubgoal21 T_cut t_lag b_open { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv_goal)).2)
          { b := 0, q := q_target } := by
    rw [h_open_err]
    exact sq_pos_of_ne_zero_t21 hq_ne
  have h_cl_sub :
      ClosedLoopMechSubgoal21 b_open t_lag { b := 0, q := 0 } { b := 0, q := q_target } z_tv0 z_tv_goal =
        { b := b_open, q := 0 } := by
    unfold ClosedLoopMechSubgoal21 SelectVoronoiSubgoal20 ProjectLatchWorld20
    dsimp only
    have hb0 : decide ((0 : Int) = 0) = true := rfl
    have hqn : decide ((0 : Int) ≠ q_target) = true := decide_eq_true (Ne.symm hq_ne)
    rw [hb0, hqn]
    rfl
  have h_cl_roll := voronoi_3stage_zero_err_t21 hb_ne hq_ne z_tv0 z_tv1 z_tv2 z_tv_goal
  -- (1b) Odd-step jitter vs bifurcation-gated consensus Reflow
  have h_odd_pos : 0 < OddStepAlternatingErrSq21 a_star a_alt := by
    unfold OddStepAlternatingErrSq21
    dsimp only
    have h0 : (a_star - a_star) * (a_star - a_star) = 0 := by
      have hz : a_star - a_star = 0 := by omega
      rw [hz]
      decide
    have h1 : 0 < (a_alt - a_star) * (a_alt - a_star) := sq_pos_of_ne_zero_t21 (by omega)
    omega
  have h_bif_unimodal : BifurcationGatedUnimodalErrSq21 a_star a_alt = 0 := by
    unfold BifurcationGatedUnimodalErrSq21 BifurcationGatedConsensusAct21
    dsimp only [cond]
    have hz : a_star - a_star = 0 := by omega
    rw [hz]
    rfl
  have h_bif_commit : BifurcationGatedConsensusAct21 true 0 a_star = a_star := rfl
  have h_bif_ne : BifurcationGatedConsensusAct21 true 0 a_star ≠ 0 := hastar_ne
  -- (1c) 1-step chord vs 2-step midpoint rotary-latch door
  have h_th_zero_ne : decide ((0 : Int) = theta_open) = false := decide_eq_false (Ne.symm htheta_ne)
  have h_chord_err :
      DoorOpenErrSq21 (OneStepLinearChordDoor21 theta_open d_target) theta_open d_target =
        d_target * d_target := by
    unfold OneStepLinearChordDoor21 StepRotaryLatchDoor21 DoorOpenErrSq21
    rw [h_th_zero_ne]
    dsimp only [cond]
    have h_t : 0 + theta_open - theta_open = 0 := by omega
    have h_d : (0 - d_target) * (0 - d_target) = d_target * d_target := by
      have hm : 0 - d_target = -d_target := by omega
      rw [hm, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [h_t, h_d]
    omega
  have h_chord_pos :
      0 < DoorOpenErrSq21 (OneStepLinearChordDoor21 theta_open d_target) theta_open d_target := by
    rw [h_chord_err]
    exact sq_pos_of_ne_zero_t21 hd_ne
  have h_mid_zero :
      DoorOpenErrSq21 (TwoStepMidpointDoor21 theta_open d_target) theta_open d_target = 0 := by
    unfold TwoStepMidpointDoor21 StepRotaryLatchDoor21 DoorOpenErrSq21
    rw [h_th_zero_ne]
    dsimp only [cond]
    have h_t1 : (0 : Int) + theta_open = theta_open := by omega
    rw [h_t1]
    have h_th_self : decide (theta_open = theta_open) = true := decide_eq_true rfl
    rw [h_th_self]
    dsimp only [cond]
    have h_tf : theta_open + 0 - theta_open = 0 := by omega
    have h_df : 0 + d_target - d_target = 0 := by omega
    rw [h_tf, h_df]
    rfl
  -- (2a) Centroid rotary aliasing
  have h_c0 : Centroid2Sum21 (-L_h) 0 L_h 0 = (0, 0) := by
    unfold Centroid2Sum21
    have hx : -L_h + L_h = 0 := by omega
    rw [hx]
    rfl
  have h_c90 : Centroid2Sum21 0 (-L_h) 0 L_h = (0, 0) := by
    unfold Centroid2Sum21
    have hy : -L_h + L_h = 0 := by omega
    rw [hy]
    rfl
  have h_cp45 : Centroid2Sum21 (-L_h) (-L_h) L_h L_h = (0, 0) := by
    unfold Centroid2Sum21
    have hx : -L_h + L_h = 0 := by omega
    rw [hx]
  have h_cm45 : Centroid2Sum21 (-L_h) L_h L_h (-L_h) = (0, 0) := by
    unfold Centroid2Sum21
    have hx : -L_h + L_h = 0 := by omega
    have hy : L_h + -L_h = 0 := by omega
    rw [hx, hy]
  have h_rot_lb := opposite_torque_regret_lb_t21 u_cent u_rot
  have h_urot_sq : 0 < u_rot * u_rot := sq_pos_of_ne_zero_t21 hurot_ne
  have h_rot_pos : 0 < OppositeTorqueRegretSq21 u_cent u_rot := by omega
  -- (2b) Second-order moments separate all 4 orientations
  have h2L_pos : 0 < (-L_h - L_h) * (-L_h - L_h) := sq_pos_of_ne_zero_t21 (by omega)
  have h_m_0_90 : CenteredMoments4x21 (-L_h) 0 L_h 0 ≠ CenteredMoments4x21 0 (-L_h) 0 L_h := by
    unfold CenteredMoments4x21
    intro h_eq
    have h_fst : (-L_h - L_h) * (-L_h - L_h) = (0 - 0) * (0 - 0) := congrArg Prod.fst h_eq
    omega
  have h_m_p45_m45 :
      CenteredMoments4x21 (-L_h) (-L_h) L_h L_h ≠ CenteredMoments4x21 (-L_h) L_h L_h (-L_h) := by
    unfold CenteredMoments4x21
    intro h_eq
    have h_cov : (-L_h - L_h) * (-L_h - L_h) = (-L_h - L_h) * (L_h - -L_h) :=
      congrArg (fun p => p.2.2) h_eq
    have h_neg : (-L_h - L_h) * (L_h - -L_h) = -((-L_h - L_h) * (-L_h - L_h)) := by
      have hr : L_h - -L_h = -(-L_h - L_h) := by omega
      rw [hr, Int.mul_neg]
    rw [h_neg] at h_cov
    omega
  have h_m_0_p45 : CenteredMoments4x21 (-L_h) 0 L_h 0 ≠ CenteredMoments4x21 (-L_h) (-L_h) L_h L_h := by
    unfold CenteredMoments4x21
    intro h_eq
    have h_vy : ((0 : Int) - 0) * (0 - 0) = (-L_h - L_h) * (-L_h - L_h) :=
      congrArg (fun p => p.2.1) h_eq
    omega
  have h_m_0_m45 : CenteredMoments4x21 (-L_h) 0 L_h 0 ≠ CenteredMoments4x21 (-L_h) L_h L_h (-L_h) := by
    unfold CenteredMoments4x21
    intro h_eq
    have h_vy : ((0 : Int) - 0) * (0 - 0) = (L_h - -L_h) * (L_h - -L_h) :=
      congrArg (fun p => p.2.1) h_eq
    have h2L_pos_pos : 0 < (L_h - -L_h) * (L_h - -L_h) := sq_pos_of_ne_zero_t21 (by omega)
    omega
  have h_m_90_p45 : CenteredMoments4x21 0 (-L_h) 0 L_h ≠ CenteredMoments4x21 (-L_h) (-L_h) L_h L_h := by
    unfold CenteredMoments4x21
    intro h_eq
    have h_vx : ((0 : Int) - 0) * (0 - 0) = (-L_h - L_h) * (-L_h - L_h) :=
      congrArg Prod.fst h_eq
    omega
  have h_m_90_m45 : CenteredMoments4x21 0 (-L_h) 0 L_h ≠ CenteredMoments4x21 (-L_h) L_h L_h (-L_h) := by
    unfold CenteredMoments4x21
    intro h_eq
    have h_vx : ((0 : Int) - 0) * (0 - 0) = (-L_h - L_h) * (-L_h - L_h) :=
      congrArg Prod.fst h_eq
    omega
  -- (3a) Multi-phase chunking
  have h_step_inv := step_invariant_chunk_pos_t21 a_const hreach_ne
  have h_pool_pos :
      0 < CrossAttnChunkErrSq21 (CrossAttnTwoStepChunk21 w_p0 w_p1 w_p0 w_p1 a_reach a_grasp) a_reach a_grasp := by
    have h_eq_step :
        CrossAttnChunkErrSq21 (CrossAttnTwoStepChunk21 w_p0 w_p1 w_p0 w_p1 a_reach a_grasp) a_reach a_grasp =
          StepInvariantChunkErrSq21 (w_p0 * a_reach + w_p1 * a_grasp) a_reach a_grasp := rfl
    rw [h_eq_step]
    exact step_invariant_chunk_pos_t21 (w_p0 * a_reach + w_p1 * a_grasp) hreach_ne
  have h_ca_zero : CrossAttnChunkErrSq21 (CrossAttnTwoStepChunk21 1 0 0 1 a_reach a_grasp) a_reach a_grasp = 0 := by
    unfold CrossAttnTwoStepChunk21 CrossAttnChunkErrSq21
    dsimp only
    have hr : 1 * a_reach + 0 * a_grasp - a_reach = 0 := by omega
    have hg : 0 * a_reach + 1 * a_grasp - a_grasp = 0 := by omega
    rw [hr, hg]
    decide
  -- (3b) Always-blended live lag vs live-passthrough stereo belief
  have h_lag_pos : 0 < AlwaysBlendedLiveLagResidSq21 tau_prior tau_up tau_side z_lag w_true := by
    unfold AlwaysBlendedLiveLagResidSq21 PrecisionGatedBeliefResidSq
    dsimp only
    have h_diff :
        (tau_prior * z_lag + 1 * tau_up * w_true + 1 * tau_side * w_true) -
          (tau_prior + 1 * tau_up + 1 * tau_side) * w_true =
          tau_prior * (z_lag - w_true) := by
      rw [Int.add_mul, Int.add_mul, Int.mul_sub]
      omega
    rw [h_diff]
    have h_tp_ne : tau_prior ≠ 0 := by omega
    have h_dz_ne : z_lag - w_true ≠ 0 := by omega
    exact sq_pos_of_ne_zero_t21 (Int.mul_ne_zero h_tp_ne h_dz_ne)
  have h_lp_live :
      LivePassthroughStereoBeliefResidSq21 1 1 1 tau_prior tau_up tau_side z_lag w_true w_true w_true = 0 := by
    unfold LivePassthroughStereoBeliefResidSq21
    have hb_live : (decide ((1 : Int) ≤ 1) && decide ((1 : Int) ≤ 1)) = true := rfl
    rw [hb_live]
    dsimp only [cond]
    have hw : w_true - w_true = 0 := by omega
    rw [hw]
    rfl
  have h_lp_single :
      LivePassthroughStereoBeliefResidSq21 1 0 1 tau_prior tau_up tau_side w_true z_dead_up w_true w_true = 0 := by
    unfold LivePassthroughStereoBeliefResidSq21 PrecisionGatedBeliefResidSq
    have hb_s : (decide ((1 : Int) ≤ 0) && decide ((1 : Int) ≤ 1)) = false := rfl
    rw [hb_s]
    dsimp only [cond]
    have h_z :
        (tau_prior * w_true + 0 * tau_up * z_dead_up + 1 * tau_side * w_true) -
          (tau_prior + 0 * tau_up + 1 * tau_side) * w_true = 0 := by
      rw [Int.add_mul, Int.add_mul]
      omega
    rw [h_z]
    rfl
  have h_lp_dual :
      LivePassthroughStereoBeliefResidSq21 1 0 0 tau_prior tau_up tau_side w_true z_dead_up z_dead_side w_true = 0 := by
    unfold LivePassthroughStereoBeliefResidSq21 PrecisionGatedBeliefResidSq
    have hb_d : (decide ((1 : Int) ≤ 0) && decide ((1 : Int) ≤ 0)) = false := rfl
    rw [hb_d]
    dsimp only [cond]
    have h_z :
        (tau_prior * w_true + 0 * tau_up * z_dead_up + 0 * tau_side * z_dead_side) -
          (tau_prior + 0 * tau_up + 0 * tau_side) * w_true = 0 := by
      rw [Int.add_mul, Int.add_mul]
      omega
    rw [h_z]
    rfl
  have h_den_single : 0 < tau_prior + 0 * tau_up + 1 * tau_side := by omega
  have h_den_dual : 0 < tau_prior + 0 * tau_up + 0 * tau_side := by omega
  exact ⟨h_open_err, h_open_pos, h_cl_sub, h_cl_roll,
    h_odd_pos, h_bif_unimodal, h_bif_commit, h_bif_ne,
    h_chord_err, h_chord_pos, h_mid_zero,
    h_c0, h_c90, h_cp45, h_cm45, h_rot_lb, h_rot_pos,
    h_m_0_90, h_m_p45_m45, h_m_0_p45, h_m_0_m45, h_m_90_p45, h_m_90_m45,
    h_step_inv, h_pool_pos, h_ca_zero,
    h_lag_pos, h_lp_live, h_den_single, h_lp_single, h_den_dual, h_lp_dual⟩
