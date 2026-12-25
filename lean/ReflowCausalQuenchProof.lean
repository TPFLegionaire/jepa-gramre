import ReflowCausalQuenchStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 19
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_pos_of_ne_zero_t19 {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    exact hmul
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

private theorem autoreg_steady_zero_t19 (scale gamma K_pol w_steady : Int) :
    AutoregActionErrSq scale gamma K_pol w_steady (K_pol * w_steady) = 0 := by
  unfold AutoregActionErrSq AutoregHistoryPolicyPred
  dsimp only
  have hlin :
      (scale - gamma) * (K_pol * w_steady) + gamma * (K_pol * w_steady) - scale * (K_pol * w_steady) = 0 := by
    rw [Int.sub_mul]
    omega
  rw [hlin]
  decide

private theorem autoreg_switch_resid_t19 (scale gamma K_pol w_switch a_prev : Int) :
    AutoregHistoryPolicyPred scale gamma K_pol w_switch a_prev - scale * (K_pol * w_switch) =
      gamma * (a_prev - K_pol * w_switch) := by
  unfold AutoregHistoryPolicyPred
  rw [Int.sub_mul, Int.mul_sub]
  omega

private theorem contact_total_energy_t19 (kappa : Int) :
    TotalEnergy8 (BilinearContactMode8 kappa) = 8 * (kappa * kappa) := by
  unfold TotalEnergy8 BilinearContactMode8
  dsimp only
  have hneg : (-kappa) * (-kappa) = kappa * kappa := by
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
  rw [hneg]
  omega

private theorem distractor_total_energy_t19 (d_tv : Int) :
    TotalEnergy8 (IndependentDistractorMode8 d_tv) = 8 * (d_tv * d_tv) := by
  unfold TotalEnergy8 IndependentDistractorMode8
  dsimp only
  have hneg : (-d_tv) * (-d_tv) = d_tv * d_tv := by
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
  rw [hneg]
  omega

private theorem contact_global_linear_zero_t19 (kappa : Int) :
    GlobalLinearScoreSq8 (BilinearContactMode8 kappa) = 0 := by
  unfold GlobalLinearScoreSq8 LinearArmCorr8 LinearActCorr8 BilinearContactMode8
  dsimp only
  have hs : kappa + kappa + -kappa + -kappa - -kappa - -kappa - kappa - kappa = 0 := by omega
  have ha : kappa + kappa - -kappa - -kappa + -kappa + -kappa - kappa - kappa = 0 := by omega
  rw [hs, ha]
  decide

private theorem contact_guarded_score_t19 (kappa : Int) :
    ContactGuardedScoreSq8 (BilinearContactMode8 kappa) = 64 * (kappa * kappa) := by
  unfold ContactGuardedScoreSq8
  rw [contact_global_linear_zero_t19 kappa]
  unfold ContactBilinearCorr8 BilinearContactMode8
  dsimp only
  have hc : kappa + kappa - -kappa - -kappa - -kappa - -kappa + kappa + kappa = 8 * kappa := by omega
  rw [hc]
  have hsq : (8 * kappa) * (8 * kappa) = 64 * (kappa * kappa) := by
    rw [Int.mul_assoc]
    have hmid : kappa * (8 * kappa) = 8 * (kappa * kappa) := by
      rw [← Int.mul_assoc, Int.mul_comm kappa 8, Int.mul_assoc]
    rw [hmid, ← Int.mul_assoc]
    rfl
  omega

private theorem distractor_guarded_zero_t19 (d_tv : Int) :
    ContactGuardedScoreSq8 (IndependentDistractorMode8 d_tv) = 0 := by
  unfold ContactGuardedScoreSq8 GlobalLinearScoreSq8 LinearArmCorr8 LinearActCorr8 ContactBilinearCorr8 IndependentDistractorMode8
  dsimp only
  have hs : d_tv + -d_tv + d_tv + -d_tv - d_tv - -d_tv - d_tv - -d_tv = 0 := by omega
  have ha : d_tv + -d_tv - d_tv - -d_tv + d_tv + -d_tv - d_tv - -d_tv = 0 := by omega
  have hc : d_tv + -d_tv - d_tv - -d_tv - d_tv - -d_tv + d_tv + -d_tv = 0 := by omega
  rw [hs, ha, hc]
  decide

/-- Complete Machine-Checked Proof of Theorem 19. -/
theorem theorem19_causal_markov_contact_quench_and_prag_reflow_proof :
    Theorem19CausalMarkovContactQuenchAndPragReflowStatement := by
  intro scale gamma K_pol w_steady w_switch a_prev z_bg
    kappa d_tv tau_joint a_mag c_mismatch K_stu K_bg b_stu K_ode N_cand
    hgamma_pos hgamma_le hswitch_ne hkappa_ne hdtv_ne
    htau_nn htau_lt hamag_ne hcm_pos hstu_cal hkbg_ne hzbg_ne hkode_ge2 hncand_ge1
  have hscale_pos : 0 < scale := by omega
  have hscale_sub_nn : 0 ≤ scale - gamma := by omega
  have hdiff_ne : a_prev - K_pol * w_switch ≠ 0 := by
    intro heq
    apply hswitch_ne
    omega
  have hgamma_ne : gamma ≠ 0 := by omega
  have hprod_ne : gamma * (a_prev - K_pol * w_switch) ≠ 0 :=
    Int.mul_ne_zero hgamma_ne hdiff_ne
  have hreg_eq :
      AutoregActionErrSq scale gamma K_pol w_switch a_prev =
        (gamma * (a_prev - K_pol * w_switch)) * (gamma * (a_prev - K_pol * w_switch)) := by
    unfold AutoregActionErrSq
    dsimp only
    rw [autoreg_switch_resid_t19 scale gamma K_pol w_switch a_prev]
  have hreg_pos : 0 < AutoregActionErrSq scale gamma K_pol w_switch a_prev := by
    rw [hreg_eq]
    exact sq_pos_of_ne_zero_t19 hprod_ne
  have hmarkov_zero : MarkovWorldActionErrSq scale K_pol w_switch z_bg = 0 := by
    unfold MarkovWorldActionErrSq MarkovWorldPolicyPred WorldSubspaceProj19
    dsimp only
    have h0 : scale * (K_pol * w_switch) - scale * (K_pol * w_switch) = 0 := by omega
    rw [h0]
    decide
  have hkappa_sq_pos : 0 < kappa * kappa := sq_pos_of_ne_zero_t19 hkappa_ne
  have hdtv_sq_pos : 0 < d_tv * d_tv := sq_pos_of_ne_zero_t19 hdtv_ne
  have hctc_en_pos : 0 < TotalEnergy8 (BilinearContactMode8 kappa) := by
    rw [contact_total_energy_t19 kappa]
    omega
  have hdtv_en_pos : 0 < TotalEnergy8 (IndependentDistractorMode8 d_tv) := by
    rw [distractor_total_energy_t19 d_tv]
    omega
  have hsel : PragSelectedTeacher a_mag (-a_mag) 0 c_mismatch = a_mag := by
    unfold PragSelectedTeacher
    have hle : (0 : Int) ≤ c_mismatch := by omega
    simp only [hle, ite_true]
  refine ⟨hscale_pos, hscale_sub_nn, autoreg_steady_zero_t19 scale gamma K_pol w_steady,
    hreg_eq, hreg_pos, hmarkov_zero, ?_, contact_global_linear_zero_t19 kappa, ?_,
    contact_guarded_score_t19 kappa, ?_, distractor_guarded_zero_t19 d_tv, ?_, ?_, hsel, ?_, ?_, ?_⟩
  · -- (1c.ii) MarkovWorldActionErrSq < AutoregActionErrSq
    omega
  · -- (2a.ii) NaiveLinearQuench8 (BilinearContactMode8 kappa) tau_joint = true
    unfold NaiveLinearQuench8
    rw [contact_global_linear_zero_t19 kappa]
    exact decide_eq_true ⟨hctc_en_pos, htau_nn⟩
  · -- (2b.ii) SelectiveContactQuench8 (BilinearContactMode8 kappa) tau_joint = false
    unfold SelectiveContactQuench8
    rw [contact_guarded_score_t19 kappa]
    apply decide_eq_false
    intro hbad
    have hle : 64 * (kappa * kappa) ≤ tau_joint := hbad.2
    omega
  · -- (2b.iv) SelectiveContactQuench8 (IndependentDistractorMode8 d_tv) tau_joint = true
    unfold SelectiveContactQuench8
    rw [distractor_guarded_zero_t19 d_tv]
    exact decide_eq_true ⟨hdtv_en_pos, htau_nn⟩
  · -- (3a) 0 < UnsteeredMidpointErrSq a_mag
    unfold UnsteeredMidpointErrSq
    have hneg_ne : 0 - a_mag ≠ 0 := by omega
    exact sq_pos_of_ne_zero_t19 hneg_ne
  · -- (3c) OneStepReflowErrSq = 0 across all z_bg
    unfold OneStepReflowErrSq OneStepPragReflowPred WorldSubspaceProj19
    dsimp only
    rw [hstu_cal, hsel]
    have h0 : a_mag - a_mag = 0 := by omega
    rw [h0]
    decide
  · -- (3d) 0 < AmbientOneStepReflowErrSq under non-zero z_bg
    unfold AmbientOneStepReflowErrSq AmbientOneStepReflowPred
    dsimp only
    have hcal_eq : K_stu * w_switch + b_stu = a_mag := by rw [hstu_cal, hsel]
    have hamb_diff : K_stu * w_switch + K_bg * z_bg + b_stu - a_mag = K_bg * z_bg := by omega
    rw [hamb_diff]
    exact sq_pos_of_ne_zero_t19 (Int.mul_ne_zero hkbg_ne hzbg_ne)
  · -- (3e) 1 < K_ode * N_cand
    have h2 : 2 * 1 ≤ K_ode * N_cand := Int.mul_le_mul hkode_ge2 hncand_ge1 (by decide) (by omega)
    omega
