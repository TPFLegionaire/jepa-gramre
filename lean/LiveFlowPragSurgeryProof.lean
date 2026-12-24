import LiveFlowPragSurgeryStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Strengthened Theorem 18
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_nonneg_t18 (z : Int) : 0 ≤ z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    omega
  · subst heq
    decide
  · have hpos : 0 < z * z := Int.mul_pos hgt hgt
    omega

private theorem sq_pos_of_ne_zero_t18 {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    exact hmul
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

private theorem mul_ne_zero_t18 {x y : Int} (hx : x ≠ 0) (hy : y ≠ 0) : x * y ≠ 0 := by
  exact Int.mul_ne_zero hx hy

private theorem parallelogram_sq_t18 (u1 u2 : Int) :
    (u1 + u2) * (u1 + u2) + (u2 - u1) * (u2 - u1) = 2 * (u1 * u1 + u2 * u2) := by
  have hexp1 : (u1 + u2) * (u1 + u2) = u1 * u1 + u1 * u2 + (u2 * u1 + u2 * u2) := by
    rw [Int.mul_add, Int.add_mul, Int.add_mul]
    omega
  have hsub : u2 - u1 = u2 + (-u1) := Int.sub_eq_add_neg
  have hexp2 : (u2 - u1) * (u2 - u1) = u2 * u2 - u2 * u1 - u1 * u2 + u1 * u1 := by
    rw [hsub, Int.mul_add, Int.add_mul, Int.add_mul]
    rw [Int.mul_neg, Int.neg_mul, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega
  have hcomm : u2 * u1 = u1 * u2 := Int.mul_comm u2 u1
  rw [hexp1, hexp2, hcomm]
  have hrhs : 2 * (u1 * u1 + u2 * u2) = (u1 * u1 + u2 * u2) + (u1 * u1 + u2 * u2) := by omega
  rw [hrhs]
  omega

/-- Exact linear cancellation of bridge noise `eps` and time `tau`:
    `(T * s1_hat - ((T - tau) * eps + tau * s1)) - (T - tau) * (s1 - eps) = T * (s1_hat - s1)`. -/
private theorem scaled_clean_vel_resid_identity (T tau eps s1 s1_hat : Int) :
    ScaledCleanWeightedVelResid T tau eps s1 s1_hat = T * (s1_hat - s1) := by
  unfold ScaledCleanWeightedVelResid DiscreteFlowBridge
  dsimp only
  have h1 : (T - tau) * eps = T * eps - tau * eps := by
    rw [Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul]
    omega
  have h2 : (T - tau) * (s1 - eps) = T * s1 - T * eps - tau * s1 + tau * eps := by
    have hs : s1 - eps = s1 + (-eps) := Int.sub_eq_add_neg
    have ht : T - tau = T + (-tau) := Int.sub_eq_add_neg
    rw [ht, hs, Int.add_mul, Int.mul_add, Int.mul_add]
    rw [Int.mul_neg, Int.neg_mul, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega
  have h3 : T * (s1_hat - s1) = T * s1_hat - T * s1 := by
    rw [Int.sub_eq_add_neg, Int.mul_add, Int.mul_neg]
    omega
  rw [h1, h2, h3]
  omega

/-- Denominator-cleared inverse-dynamics recovery identity: when `K_idm * B_gain = scale`,
    `K_idm * (B_gain * a + drift0) - K_idm * drift0 = scale * a` for ANY integers `K_idm, B_gain, scale`. -/
private theorem calibrated_idm_recovers_scaled_action
    {K_idm B_gain scale : Int} (hKB : K_idm * B_gain = scale) (drift0 a : Int) :
    LinearResidualIDM K_idm (K_idm * drift0) (TrueWorldResidual B_gain a drift0) = scale * a := by
  unfold LinearResidualIDM TrueWorldResidual
  rw [Int.mul_add, ← Int.mul_assoc K_idm B_gain a, hKB]
  omega

theorem theorem18_live_flow_prag_and_edge_surgery_proof :
    Theorem18_LiveFlowPragAndTropicalEdgeSurgery := by
  intro T tau eps s1 s1_hat delta_bg c_col s_a s_b var_min
  intro K_idm B_gain scale drift0 bias_any ds_uncond a1 a2 a_exec ds_obs_bg ds_pred_bg
  intro tau_surg w_block bg_shift c_door c_alt1 c_alt2
  intro hs_ne hbg_ne hvmin_pos hvmin_le ha_ne hsc_ne hKB hts_nn hts_w hts_bg hcd_lt
  have hbg0 : ProjectedSurpriseSq true false 0 bg_shift = 0 := by
    rfl
  have hbg_amb : ProjectedSurpriseSq true true 0 bg_shift = bg_shift * bg_shift := by
    unfold ProjectedSurpriseSq SubspaceProj2D
    dsimp only
    simp only [ite_true]
    omega
  have hw_sq : ProjectedSurpriseSq true false w_block bg_shift = w_block * w_block := by
    unfold ProjectedSurpriseSq SubspaceProj2D
    dsimp only
    simp only [ite_true, Bool.false_eq_true, ite_false]
    omega
  have hsev_false : SurpriseSeversEdge 0 tau_surg = false := by
    unfold SurpriseSeversEdge
    have h_not : ¬ (tau_surg < 0) := by omega
    exact decide_eq_false h_not
  have hsev_amb_true : SurpriseSeversEdge (bg_shift * bg_shift) tau_surg = true := by
    unfold SurpriseSeversEdge
    exact decide_eq_true hts_bg
  have hsev_true : SurpriseSeversEdge (w_block * w_block) tau_surg = true := by
    unfold SurpriseSeversEdge
    exact decide_eq_true hts_w
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1a.i) Exact clean-latent (T - tau)^2 velocity equivalence & noise cancellation
    rw [scaled_clean_vel_resid_identity]
  · -- (1a.ii) SubspaceLiveFlowEndpointErrSq s1 s1 = 0
    unfold SubspaceLiveFlowEndpointErrSq
    have h0 : s1 - s1 = 0 := by omega
    rw [h0]
    decide
  · -- (1a.iii) 0 < AmbientLiveFlowEndpointErrSq s1 s1 delta_bg
    unfold AmbientLiveFlowEndpointErrSq
    have hdiff : s1 - (s1 + delta_bg) = -delta_bg := by omega
    rw [hdiff]
    have hneg_ne : -delta_bg ≠ 0 := by omega
    exact sq_pos_of_ne_zero_t18 hneg_ne
  · -- (1b.i) UnanchoredLiveTargetLoss c_col c_col = 0
    unfold UnanchoredLiveTargetLoss
    have h0 : c_col - c_col = 0 := by omega
    rw [h0]
    decide
  · -- (1b.ii) UnanchoredLiveTargetLoss c_col c_col < UnanchoredLiveTargetLoss s1_hat s1
    unfold UnanchoredLiveTargetLoss
    have h0 : c_col - c_col = 0 := by omega
    rw [h0]
    have hz : (0 : Int) * 0 = 0 := by decide
    rw [hz]
    have hdiff_ne : s1_hat - s1 ≠ 0 := by omega
    exact sq_pos_of_ne_zero_t18 hdiff_ne
  · -- (1b.iii) GramAnchoredLiveTargetLoss var_min c_col c_col c_col c_col = var_min
    unfold GramAnchoredLiveTargetLoss TwoPointVarSq
    dsimp only
    have h0 : c_col - c_col = 0 := by omega
    rw [h0]
    have hz : (0 : Int) * 0 = 0 := by decide
    rw [hz]
    simp only [hvmin_pos, ite_true]
    omega
  · -- (1b.iv) 0 < GramAnchoredLiveTargetLoss var_min c_col c_col c_col c_col
    unfold GramAnchoredLiveTargetLoss TwoPointVarSq
    dsimp only
    have h0 : c_col - c_col = 0 := by omega
    rw [h0]
    have hz : (0 : Int) * 0 = 0 := by decide
    rw [hz]
    simp only [hvmin_pos, ite_true]
    omega
  · -- (1b.v) GramAnchoredLiveTargetLoss var_min s_a s_b s1 s1 = 0
    unfold GramAnchoredLiveTargetLoss
    dsimp only
    have hnot_lt : ¬ (TwoPointVarSq s_a s_b < var_min) := by omega
    simp only [hnot_lt, ite_false]
    have h0 : s1 - s1 = 0 := by omega
    rw [h0]
    decide
  · -- (2a.i) 0 < (scale * (a1 - a2))^2
    have ha_diff : a1 - a2 ≠ 0 := by omega
    have hprod_ne : scale * (a1 - a2) ≠ 0 := mul_ne_zero_t18 hsc_ne ha_diff
    exact sq_pos_of_ne_zero_t18 hprod_ne
  · -- (2a.ii) (scale * (a1 - a2))^2 <= 2 * ActionBlindPragTwoActionErr ...
    unfold ActionBlindPragTwoActionErr
    dsimp only
    have hpar :=
      parallelogram_sq_t18
        (LinearResidualIDM K_idm bias_any ds_uncond - scale * a1)
        (LinearResidualIDM K_idm bias_any ds_uncond - scale * a2)
    have hdiff_eq :
        (LinearResidualIDM K_idm bias_any ds_uncond - scale * a2) -
          (LinearResidualIDM K_idm bias_any ds_uncond - scale * a1) = scale * (a1 - a2) := by
      have hmul_sub : scale * (a1 - a2) = scale * a1 - scale * a2 := by
        rw [Int.sub_eq_add_neg, Int.mul_add, Int.mul_neg]
        omega
      omega
    rw [hdiff_eq] at hpar
    have hsum_nn :
        0 ≤ ((LinearResidualIDM K_idm bias_any ds_uncond - scale * a1) +
             (LinearResidualIDM K_idm bias_any ds_uncond - scale * a2)) *
            ((LinearResidualIDM K_idm bias_any ds_uncond - scale * a1) +
             (LinearResidualIDM K_idm bias_any ds_uncond - scale * a2)) :=
      sq_nonneg_t18
        ((LinearResidualIDM K_idm bias_any ds_uncond - scale * a1) +
         (LinearResidualIDM K_idm bias_any ds_uncond - scale * a2))
    omega
  · -- (2b) Exact ker W_H shift invariance & zero ORAG + PRAG error for action-grounded U_world predictor
    unfold DualOragPragProjectedErr SubspaceProj2D
    dsimp only
    simp only [ite_true]
    rw [calibrated_idm_recovers_scaled_action hKB drift0 a_exec]
    have h0 : scale * a_exec - scale * a_exec = 0 := by omega
    rw [h0]
    decide
  · -- (3a.i) ProjectedSurpriseSq true false 0 bg_shift = 0
    exact hbg0
  · -- (3a.ii) SurpriseSeversEdge (ProjectedSurpriseSq true false 0 bg_shift) tau_surg = false
    rw [hbg0]
    exact hsev_false
  · -- (3a.iii) Ambient false-positive sever under pure ker W_H flash
    rw [hbg_amb]
    exact hsev_amb_true
  · -- (3a.iv) Nominal doorway cost c_door preserved under arbitrary background shift in U_world
    rw [hbg0, hsev_false]
    unfold TwoRouteTropicalShortestCost
    dsimp only
    have hle : c_door ≤ c_alt1 + c_alt2 := by omega
    simp only [hle, ite_true]
    rfl
  · -- (3b.i) Slammed doorway triggers SurpriseSeversEdge = true in U_world
    rw [hw_sq]
    exact hsev_true
  · -- (3b.ii) Severed graph immediately routes via alternate detour c_alt1 + c_alt2
    rw [hw_sq, hsev_true]
    unfold TwoRouteTropicalShortestCost
    rfl
  · -- (3b.iii) Nominal route cost strictly smaller than post-surgery detour cost
    rw [hw_sq, hsev_true]
    unfold TwoRouteTropicalShortestCost
    dsimp only
    have hle : c_door ≤ c_alt1 + c_alt2 := by omega
    simp only [hle, ite_true]
    exact hcd_lt
