import CuriosityStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 10
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

theorem theorem10_gramian_curiosity_noisy_tv_proof : Theorem10_GramianCuriosityNoisyTVImmunity := by
  intro e_ctrl K_null xi_tv xi_base eps_tv eps_base hK hectrl htv heps_base heps_tv
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold AmbientCuriosityReward
    have hsub : K_null * (xi_tv - xi_base) = K_null * xi_tv - K_null * xi_base :=
      Int.mul_sub K_null xi_tv xi_base
    rw [hsub] at htv
    omega
  · rfl
  · unfold GramianProjectedCuriosity
    exact hectrl
  · unfold GramianQuenchedCuriosity
    have hnonneg_base : 0 ≤ K_null * eps_base := Int.mul_nonneg (Int.le_of_lt hK) heps_base
    omega
