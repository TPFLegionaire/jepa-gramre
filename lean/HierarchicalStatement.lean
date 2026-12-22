/-
  Formal Problem Statement for v1.2.0 Hierarchical Multi-Horizon Gramian Planning (H-JEPA)
  in Lean 4.36.0:
    Theorem 14: Slow-Distractor Collapse of Ambient Hierarchical JEPA, Voronoi Transition-Witnessed
                Barrier Non-Tunneling, Non-Convex Barrier Trap of Monotone Euclidean Controllers,
                and Goal-Ego Nuisance Masking in `U_ctc`.
-/

/-- Unconstrained ambient top-1 slow-feature selector (`true` iff the physical world mode
    beats the slow background drift mode in raw temporal persistence / variance). -/
def AmbientTopSlowSelectsWorld (s_phys s_bg : Int) : Bool :=
  decide (s_bg < s_phys)

/-- `U_world`-filtered macro persistence score: modes outside `U_world = U_ctrl + U_ctc`
    (`in_world = false`, i.e., `ker W_H` clutter and pruned holonomic ego-shadows) receive
    exact score `0` before hierarchical macro-mode selection. -/
def WorldProjectedSlowScore (in_world : Bool) (s_score : Int) : Int :=
  if in_world then s_score else 0

/-- Thresholded macro-mode classifier (`true` iff projected persistence exceeds `tau_slow > 0`). -/
def MacroThresholdSelects (tau_slow score : Int) : Bool :=
  decide (tau_slow < score)

/-- Squared macro subgoal drift injected by `k_bg` retained slow background channels when
    ambient lighting or background video shifts by `bg_shift`. -/
def AmbientSlowSubgoalDrift (k_bg bg_shift : Int) : Int :=
  k_bg * (bg_shift * bg_shift)

/-- Directed Voronoi transition-witnessed graph edge predicate over `N` observed transitions:
    an edge `u -> v` exists iff some observed transition `m` starts in cell `u` and ends in cell `v`. -/
def VoronoiEdgeWitnessed {N : Nat} (cell_start cell_end : Fin N → Nat) (u v : Nat) : Prop :=
  ∃ m : Fin N, cell_start m = u ∧ cell_end m = v

/-- Physical barrier non-crossing invariant: no observed physical transition crosses between
    cells on opposite sides (`side c : Bool`) of an impenetrable barrier cut. -/
def NoTransitionCrossesBarrier {N : Nat} (side : Nat → Bool) (cell_start cell_end : Fin N → Nat) : Prop :=
  ∀ m : Fin N, side (cell_start m) = side (cell_end m)

/-- Squared 2D Euclidean distance `(x1 - x2)^2 + (y1 - y2)^2` in planar `U_world` coordinates. -/
def SqDist2D (x1 y1 x2 y2 : Int) : Int :=
  (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2)

/-- Two-hop geodesic cost-to-go along a collision-free latent reachability path
    `s_stuck --(c_leg1)--> s_waypoint --(c_leg2)--> s_goal`. -/
def GeodesicCostAtDeadEnd (c_leg1 c_leg2 : Int) : Int :=
  c_leg1 + c_leg2

def GeodesicCostAtWaypoint (c_leg2 : Int) : Int :=
  c_leg2

def GeodesicCostAtGoal : Int :=
  0

/-- Full unmasked `U_world` goal distance `(e_end - e_goal)^2 + (o_end - o_goal)^2` versus
    `U_ctc`-masked passive-object goal distance `(o_end - o_goal)^2` when the goal snapshot
    contains a nuisance parked robot ego pose `e_goal != e_end`. -/
def UnmaskedWorldGoalCost (e_end e_goal o_end o_goal : Int) : Int :=
  (e_end - e_goal) * (e_end - e_goal) + (o_end - o_goal) * (o_end - o_goal)

def ObjectSubspaceGoalCost (o_end o_goal : Int) : Int :=
  (o_end - o_goal) * (o_end - o_goal)

/-- Theorem 14 Statement (`H-JEPA Multi-Horizon Subgoal Reachability, Barrier Non-Tunneling & Slow-Distractor Immunity`):
    (1) **Slow-Distractor Hijack Reversal:** When an uncontrollable slow background mode in `ker W_H`
        exceeds physical world persistence (`0 < tau_slow < s_phys < s_bg`), ambient top-1 slow selection
        fails (`AmbientTopSlowSelectsWorld s_phys s_bg = false`) with positive shift drift, whereas
        `U_world`-projected macro thresholding selects the physical mode (`= true`) and rejects `ker W_H` (`= false`).
    (2) **Voronoi Witness Barrier Non-Tunneling:** For any finite transition dataset where no physical
        transition crosses a barrier cut (`NoTransitionCrossesBarrier side cell_start cell_end`),
        no witnessed Voronoi graph edge connects opposite barrier sides (`side u = side v`).
    (3) **Non-Convex Barrier Trap vs. Geodesic Subgoal Detour:** Lateral bypass `(x_clear, y_wall)`
        strictly increases Euclidean goal distance while strictly decreasing two-hop geodesic cost-to-go.
    (4) **Goal-Ego Nuisance Masking:** `U_ctc` object-subspace goal cost eliminates spurious ego-pose penalty. -/
def Theorem14_HierarchicalGramianSubgoalReachability : Prop :=
  ∀ {N : Nat} (side : Nat → Bool) (cell_start cell_end : Fin N → Nat)
    (tau_slow s_phys s_bg k_bg bg_shift
     y_cand y_wall y_goal x_clear c_leg1 c_leg2
     e_end e_goal o_goal : Int),
    NoTransitionCrossesBarrier side cell_start cell_end →
    0 < tau_slow →
    tau_slow < s_phys →
    s_phys < s_bg →
    0 < k_bg →
    bg_shift ≠ 0 →
    y_cand ≤ y_wall →
    y_wall < y_goal →
    x_clear ≠ 0 →
    0 < c_leg1 →
    0 < c_leg2 →
    e_end ≠ e_goal →
    AmbientTopSlowSelectsWorld s_phys s_bg = false ∧
    0 < AmbientSlowSubgoalDrift k_bg bg_shift ∧
    MacroThresholdSelects tau_slow (WorldProjectedSlowScore true s_phys) = true ∧
    MacroThresholdSelects tau_slow (WorldProjectedSlowScore false s_bg) = false ∧
    (∀ u v : Nat, VoronoiEdgeWitnessed cell_start cell_end u v → side u = side v) ∧
    0 < SqDist2D 0 y_wall 0 y_goal ∧
    SqDist2D 0 y_wall 0 y_goal ≤ SqDist2D 0 y_cand 0 y_goal ∧
    SqDist2D 0 y_wall 0 y_goal < SqDist2D x_clear y_wall 0 y_goal ∧
    GeodesicCostAtWaypoint c_leg2 < GeodesicCostAtDeadEnd c_leg1 c_leg2 ∧
    GeodesicCostAtGoal < GeodesicCostAtWaypoint c_leg2 ∧
    0 < UnmaskedWorldGoalCost e_end e_goal o_goal o_goal ∧
    ObjectSubspaceGoalCost o_goal o_goal = 0
