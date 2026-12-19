import KalmanStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 12
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

theorem theorem12_kalman_minimal_realization_proof : Theorem12_KalmanMinimalRealizationDuality := by
  intro w_act w_obj w_null o_act o_obj o_null tau_w tau_o c_obj v_obj k_null bg_shift eps_null
  intro hw_act hw_obj ho_obj hw_null ho_null hc_pos hv_pos hk_pos heps_lt
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold ControllabilityOnlyKeep
    intro hcontra
    omega
  · unfold PreContactPolicyRegret
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hc2 : 0 < c_obj * c_obj := Int.mul_pos hc_pos hc_pos
    exact Int.mul_pos hc2 hv_pos
  · unfold KalmanMinimalKeep
    exact Or.inl hw_act
  · unfold KalmanMinimalKeep
    exact Or.inr ho_obj
  · unfold KalmanMinimalKeep
    intro hcontra
    cases hcontra with
    | inl h1 => omega
    | inr h2 => omega
  · unfold PreContactPolicyRegret
    rfl
  · unfold ShiftedBackgroundPlanningNoise
    exact Int.mul_lt_mul_of_pos_left heps_lt hk_pos
