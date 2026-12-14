import ZenithUSMath.OrderedField

/-!
# ZenithUSMath.PhaseCoherence

Formally verified complex baseband I/Q and $S^1$ phase-coherence operators for
ultrasound beamforming and speckle/clutter suppression:
1. Unconditional nonsingularity and strict unit-disk bound of regularized baseband I/Q
   normalization `(I, Q) / sqrt(I^2 + Q^2 + eps)`.
2. Exact Clifford `Cl(2,0)` baseband I/Q rotor energy isometry (`I'^2 + Q'^2 = I^2 + Q^2`)
   and wedge bivector antisymmetry.
3. Exact Kuramoto / Phase Coherence Factor (PCF) properties on `S^1`:
   - Constructive in-phase echoes yield maximal coherence `R^2 = 1`.
   - Antiphase destructive clutter/speckle collapses to exact `R^2 = 0`.
   - For ANY pair of unit phasors on `S^1`, `0 <= R^2 <= 1` unconditionally.
   - Discrete `S^1` Kuramoto phase update is tangent-orthogonal and unconditionally nonsingular.
4. Pole-free Padé `[2/2]` activation (`denom >= 1`) and exact algebraic `RationalSquash`
   bounds `|psi(z)| < 1`.
-/

namespace ZenithUSMath.PhaseCoherence

open ZenithUSMath

section PhaseOperators

variable {F : Type} [OrderedField F]

/-- Unconditional positivity of regularized acoustic envelope squared `I^2 + Q^2 + eps > 0`. -/
theorem iq_safe_norm_denom_sq_pos {i q eps : F} (heps : 0 < eps) :
    0 < i * i + q * q + eps := by
  have hiq : 0 ≤ i * i + q * q := by
    have h := add_le_add (sq_nonneg i) (sq_nonneg q)
    rw [add_zero] at h
    exact h
  have h := add_lt_add_left heps (i * i + q * q)
  rw [add_zero] at h
  exact lt_of_le_of_lt hiq h

/-- **STRICT UNIT-DISK BOUND OF NORMALIZED BASEBAND I/Q**:
    For any `(I, Q)` and `eps > 0`, `I^2 / (I^2 + Q^2 + eps) + Q^2 / (I^2 + Q^2 + eps) < 1`. -/
theorem iq_normalized_energy_lt_one {i q eps : F} (heps : 0 < eps) :
    (i * i + q * q) / (i * i + q * q + eps) < 1 := by
  have hden : 0 < i * i + q * q + eps := iq_safe_norm_denom_sq_pos heps
  have hlt : i * i + q * q < i * i + q * q + eps := by
    have h := add_lt_add_left heps (i * i + q * q)
    rw [add_zero] at h
    exact h
  exact div_lt_one_of_lt hlt hden

/-- **CLIFFORD `Cl(2,0)` BASEBAND I/Q ROTOR ISOMETRY**:
    Rotating acoustic quadrature `(I, Q)` by unit rotor `(c, s)` (`c^2 + s^2 = 1`) preserves
    exact envelope energy: `(c*I - s*Q)^2 + (s*I + c*Q)^2 = I^2 + Q^2`. -/
theorem clifford_iq_rotor_isometry {i q c s : F} (hunit : c * c + s * s = 1) :
    (c * i - s * q) * (c * i - s * q) + (s * i + c * q) * (s * i + c * q) =
      i * i + q * q := by
  have h1 : (c * i - s * q) * (c * i - s * q) =
      (c * c) * (i * i) + (s * s) * (q * q) + -((c * s) * (i * q) + (c * s) * (i * q)) := by
    rw [sub_def, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
        mul_neg, neg_mul, neg_mul_neg]
    have t1 : c * i * (c * i) = (c * c) * (i * i) := by
      rw [OrderedField.mul_assoc c i, ← OrderedField.mul_assoc i c i,
          OrderedField.mul_comm i c, OrderedField.mul_assoc c i i, ← OrderedField.mul_assoc]
    have t2 : s * q * (s * q) = (s * s) * (q * q) := by
      rw [OrderedField.mul_assoc s q, ← OrderedField.mul_assoc q s q,
          OrderedField.mul_comm q s, OrderedField.mul_assoc s q q, ← OrderedField.mul_assoc]
    have t3 : c * i * (s * q) = (c * s) * (i * q) := by
      rw [OrderedField.mul_assoc c i, ← OrderedField.mul_assoc i s q,
          OrderedField.mul_comm i s, OrderedField.mul_assoc s i q, ← OrderedField.mul_assoc]
    have t4 : s * q * (c * i) = (c * s) * (i * q) := by
      rw [OrderedField.mul_comm (s * q) (c * i)]
      exact t3
    rw [t1, t2, t3, t4, neg_add_rev]
    let A := c * c * (i * i)
    let B := s * s * (q * q)
    let X := -((c * s) * (i * q))
    change (A + X) + (X + B) = (A + B) + (X + X)
    rw [OrderedField.add_comm X B, OrderedField.add_assoc A X (B + X),
        ← OrderedField.add_assoc X B X, OrderedField.add_comm X B,
        OrderedField.add_assoc B X X, ← OrderedField.add_assoc A B (X + X)]
  have h2 : (s * i + c * q) * (s * i + c * q) =
      (s * s) * (i * i) + (c * c) * (q * q) + ((c * s) * (i * q) + (c * s) * (i * q)) := by
    rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
    have t1 : s * i * (s * i) = (s * s) * (i * i) := by
      rw [OrderedField.mul_assoc s i, ← OrderedField.mul_assoc i s i,
          OrderedField.mul_comm i s, OrderedField.mul_assoc s i i, ← OrderedField.mul_assoc]
    have t2 : c * q * (c * q) = (c * c) * (q * q) := by
      rw [OrderedField.mul_assoc c q, ← OrderedField.mul_assoc q c q,
          OrderedField.mul_comm q c, OrderedField.mul_assoc c q q, ← OrderedField.mul_assoc]
    have t3 : s * i * (c * q) = (c * s) * (i * q) := by
      rw [OrderedField.mul_assoc s i, ← OrderedField.mul_assoc i c q,
          OrderedField.mul_comm i c, OrderedField.mul_assoc c i q, ← OrderedField.mul_assoc,
          OrderedField.mul_comm s c]
    have t4 : c * q * (s * i) = (c * s) * (i * q) := by
      rw [OrderedField.mul_comm (c * q) (s * i)]
      exact t3
    rw [t1, t2, t3, t4]
    let A := s * s * (i * i)
    let B := c * c * (q * q)
    let X := (c * s) * (i * q)
    change (A + X) + (X + B) = (A + B) + (X + X)
    rw [OrderedField.add_comm X B, OrderedField.add_assoc A X (B + X),
        ← OrderedField.add_assoc X B X, OrderedField.add_comm X B,
        OrderedField.add_assoc B X X, ← OrderedField.add_assoc A B (X + X)]
  rw [h1, h2]
  let P1 := c * c * (i * i) + s * s * (q * q)
  let P2 := s * s * (i * i) + c * c * (q * q)
  let K := (c * s) * (i * q) + (c * s) * (i * q)
  change (P1 + -K) + (P2 + K) = i * i + q * q
  have hcancel : (P1 + -K) + (P2 + K) = P1 + P2 := by
    rw [OrderedField.add_assoc P1 (-K) (P2 + K), ← OrderedField.add_assoc (-K) P2 K,
        OrderedField.add_comm (-K) P2, OrderedField.add_assoc P2 (-K) K,
        neg_add, add_zero]
  rw [hcancel]
  change (c * c * (i * i) + s * s * (q * q)) + (s * s * (i * i) + c * c * (q * q)) =
         i * i + q * q
  rw [OrderedField.add_assoc, ← OrderedField.add_assoc (s * s * (q * q)),
      OrderedField.add_comm (s * s * (q * q)) (s * s * (i * i)),
      OrderedField.add_assoc (s * s * (i * i)),
      ← OrderedField.add_assoc (c * c * (i * i)),
      ← right_distrib (c * c) (s * s) (i * i),
      OrderedField.add_comm (s * s * (q * q)) (c * c * (q * q)),
      ← right_distrib (c * c) (s * s) (q * q),
      hunit, OrderedField.one_mul, OrderedField.one_mul]

/-- **CLIFFORD WEDGE BIVECTOR ANTISYMMETRY**: `i1*q2 - q1*i2 = -(i2*q1 - q2*i1)`. -/
theorem clifford_iq_wedge_antisymm (i1 q1 i2 q2 : F) :
    i1 * q2 - q1 * i2 = -(i2 * q1 - q2 * i1) := by
  rw [sub_def, sub_def, neg_add_rev, neg_neg,
      OrderedField.mul_comm i2 q1, OrderedField.mul_comm q2 i1, OrderedField.add_comm]

/-- Squared local Kuramoto / Phase Coherence Order Parameter `R^2` of two unit phasors:
    `R^2 = ((u1+u2)/2)^2 + ((v1+v2)/2)^2`. -/
def kuramotoOrderSq2 (u1 v1 u2 v2 : F) : F :=
  let two : F := 1 + 1
  ((u1 + u2) / two) * ((u1 + u2) / two) + ((v1 + v2) / two) * ((v1 + v2) / two)

private theorem two_pos : (0 : F) < 1 + 1 := by
  have h := add_lt_add_left (zero_lt_one (F := F)) (1 : F)
  rw [add_zero] at h
  exact lt_trans zero_lt_one h

private theorem two_ne_zero : (1 + 1 : F) ≠ 0 := ne_of_gt two_pos

private theorem add_self_div_two (x : F) : (x + x) / (1 + 1) = x := by
  have h1 : x + x = x * (1 + 1) := by
    rw [OrderedField.left_distrib, mul_one]
  rw [h1, div_def, OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ two_ne_zero, mul_one]

/-- **CONSTRUCTIVE IN-PHASE ECHO PRESERVATION**:
    When two adjacent ultrasound echoes are phase-aligned (`u1=u2, v1=v2` on `S^1`),
    the Kuramoto order parameter achieves maximal coherence `R^2 = 1`. -/
theorem kuramoto_coherent_constructive {u v : F} (hunit : u * u + v * v = 1) :
    kuramotoOrderSq2 u v u v = 1 := by
  unfold kuramotoOrderSq2
  dsimp only
  rw [add_self_div_two, add_self_div_two]
  exact hunit

/-- **ANTIPHASE CLUTTER / SPECKLE ANNIHILATION**:
    When two echoes are in destructive antiphase (`u2 = -u1, v2 = -v1`),
    the Kuramoto phase coherence order parameter collapses identically to `R^2 = 0`. -/
theorem kuramoto_antiphase_annihilation (u v : F) :
    kuramotoOrderSq2 u v (-u) (-v) = 0 := by
  unfold kuramotoOrderSq2
  dsimp only
  rw [OrderedField.add_neg, OrderedField.add_neg, div_def, zero_mul, mul_zero, add_zero]

/-- **UNIVERSAL KURAMOTO PHASE COHERENCE BOUND `0 <= R^2 <= 1`**:
    For ANY two unit phasors on `S^1`, `0 <= R^2 <= 1` unconditionally. -/
theorem kuramoto_order_param_sq_bounds {u1 v1 u2 v2 : F}
    (h1 : u1 * u1 + v1 * v1 = 1) (h2 : u2 * u2 + v2 * v2 = 1) :
    0 ≤ kuramotoOrderSq2 u1 v1 u2 v2 ∧ kuramotoOrderSq2 u1 v1 u2 v2 ≤ 1 := by
  unfold kuramotoOrderSq2
  dsimp only
  constructor
  · have h := add_le_add (sq_nonneg ((u1 + u2) / (1 + 1))) (sq_nonneg ((v1 + v2) / (1 + 1)))
    rw [add_zero] at h
    exact h
  · let two : F := 1 + 1
    let four : F := two * two
    have hfour_pos : 0 < four := mul_pos two_pos two_pos
    have hrew : ((u1 + u2) / two) * ((u1 + u2) / two) + ((v1 + v2) / two) * ((v1 + v2) / two) =
        ((u1 + u2) * (u1 + u2) + (v1 + v2) * (v1 + v2)) / four := by
      have hsq : ∀ a : F, (a / two) * (a / two) = (a * a) / four := by
        intro a
        rw [div_def, div_def]
        have hinv : OrderedField.inv two * OrderedField.inv two = OrderedField.inv four := by
          have hne : four ≠ 0 := ne_of_gt hfour_pos
          have hmul : four * (OrderedField.inv two * OrderedField.inv two) = 1 := by
            change (two * two) * (OrderedField.inv two * OrderedField.inv two) = 1
            rw [OrderedField.mul_assoc two two, ← OrderedField.mul_assoc two (OrderedField.inv two),
                OrderedField.mul_inv_cancel _ two_ne_zero, OrderedField.one_mul,
                OrderedField.mul_inv_cancel _ two_ne_zero]
          have h3 := congrArg (OrderedField.inv four * ·) hmul
          rw [← OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv four) four,
              OrderedField.mul_inv_cancel _ hne, OrderedField.one_mul, mul_one] at h3
          exact h3
        rw [OrderedField.mul_assoc a (OrderedField.inv two),
            ← OrderedField.mul_assoc (OrderedField.inv two) a,
            OrderedField.mul_comm (OrderedField.inv two) a,
            OrderedField.mul_assoc a (OrderedField.inv two),
            ← OrderedField.mul_assoc a a, hinv]
      rw [hsq (u1 + u2), hsq (v1 + v2), div_def, div_def, div_def, ← right_distrib]
    rw [hrew]
    apply div_le_one_of_le _ hfour_pos
    -- Parallelogram identity: (u1+u2)^2 + (u1-u2)^2 = 2*u1^2 + 2*u2^2
    have hpara : ∀ a b : F, (a + b) * (a + b) + (a - b) * (a - b) =
        two * (a * a + b * b) := by
      intro a b
      have hp : (a + b) * (a + b) = a * a + b * b + (a * b + a * b) := by
        rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
            OrderedField.mul_comm b a]
        let A := a * a
        let B := b * b
        let X := a * b
        change (A + X) + (X + B) = (A + B) + (X + X)
        rw [OrderedField.add_comm X B, OrderedField.add_assoc A X (B + X),
            ← OrderedField.add_assoc X B X, OrderedField.add_comm X B,
            OrderedField.add_assoc B X X, ← OrderedField.add_assoc A B (X + X)]
      have hm : (a - b) * (a - b) = a * a + b * b + -(a * b + a * b) := by
        rw [sub_def, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
            mul_neg, neg_mul, neg_mul_neg, OrderedField.mul_comm b a, neg_add_rev]
        let A := a * a
        let B := b * b
        let X := -(a * b)
        change (A + X) + (X + B) = (A + B) + (X + X)
        rw [OrderedField.add_comm X B, OrderedField.add_assoc A X (B + X),
            ← OrderedField.add_assoc X B X, OrderedField.add_comm X B,
            OrderedField.add_assoc B X X, ← OrderedField.add_assoc A B (X + X)]
      rw [hp, hm]
      let S := a * a + b * b
      let K := a * b + a * b
      change (S + K) + (S + -K) = (1 + 1) * S
      rw [OrderedField.add_assoc S K (S + -K), ← OrderedField.add_assoc K S (-K),
          OrderedField.add_comm K S, OrderedField.add_assoc S K (-K),
          OrderedField.add_neg, add_zero, right_distrib, OrderedField.one_mul]
    have hsum : ((u1 + u2) * (u1 + u2) + (v1 + v2) * (v1 + v2)) +
                ((u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2)) = four := by
      have hreorder : ((u1 + u2) * (u1 + u2) + (v1 + v2) * (v1 + v2)) +
                      ((u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2)) =
                      ((u1 + u2) * (u1 + u2) + (u1 - u2) * (u1 - u2)) +
                      ((v1 + v2) * (v1 + v2) + (v1 - v2) * (v1 - v2)) := by
        rw [OrderedField.add_assoc, ← OrderedField.add_assoc ((v1 + v2) * (v1 + v2)),
            OrderedField.add_comm ((v1 + v2) * (v1 + v2)) ((u1 - u2) * (u1 - u2)),
            OrderedField.add_assoc ((u1 - u2) * (u1 - u2)),
            ← OrderedField.add_assoc]
      rw [hreorder, hpara u1 u2, hpara v1 v2, ← OrderedField.left_distrib two]
      have hregroup : (u1 * u1 + u2 * u2) + (v1 * v1 + v2 * v2) =
                      (u1 * u1 + v1 * v1) + (u2 * u2 + v2 * v2) := by
        rw [OrderedField.add_assoc, ← OrderedField.add_assoc (u2 * u2),
            OrderedField.add_comm (u2 * u2) (v1 * v1),
            OrderedField.add_assoc (v1 * v1), ← OrderedField.add_assoc]
      rw [hregroup, h1, h2]
    have hdiff_nonneg : 0 ≤ (u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2) := by
      have h := add_le_add (sq_nonneg (u1 - u2)) (sq_nonneg (v1 - v2))
      rw [add_zero] at h
      exact h
    have hle := OrderedField.add_le_add_left hdiff_nonneg ((u1 + u2) * (u1 + u2) + (v1 + v2) * (v1 + v2))
    rw [add_zero, hsum] at hle
    exact hle

/-- **KURAMOTO `S^1` TANGENT ORTHOGONALITY**:
    For unit phasor `(u, v)`, tangent velocity `d * (-v, u)` is strictly orthogonal to `(u, v)`. -/
theorem kuramoto_s1_tangent_orthogonal (u v d : F) :
    u * (d * (-v)) + v * (d * u) = 0 := by
  rw [mul_neg, mul_neg, ← OrderedField.mul_assoc u d v, OrderedField.mul_comm u d,
      OrderedField.mul_assoc d u v, ← OrderedField.mul_assoc v d u,
      OrderedField.mul_comm v d, OrderedField.mul_assoc d v u,
      OrderedField.mul_comm v u, neg_add]

/-- **KURAMOTO `S^1` STEP UNCONDITIONAL NONSINGULARITY**:
    After stepping along tangent `(u - d*v, v + d*u)` from `u^2 + v^2 = 1`, the new squared
    norm is `1 + d^2 >= 1 > 0` (impossible to divide by zero when re-projecting to `S^1`). -/
theorem kuramoto_s1_step_nonsingular {u v d : F} (hunit : u * u + v * v = 1) :
    0 < (u - d * v) * (u - d * v) + (v + d * u) * (v + d * u) := by
  have hnorm : (u - d * v) * (u - d * v) + (v + d * u) * (v + d * u) = 1 + d * d := by
    have h1 : (u - d * v) * (u - d * v) = u * u + (d * d) * (v * v) + -(d * (u * v) + d * (u * v)) := by
      rw [sub_def, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
          mul_neg, neg_mul, neg_mul_neg]
      have t1 : d * v * (d * v) = (d * d) * (v * v) := by
        rw [OrderedField.mul_assoc d v, ← OrderedField.mul_assoc v d v,
            OrderedField.mul_comm v d, OrderedField.mul_assoc d v v, ← OrderedField.mul_assoc]
      have t2 : u * (d * v) = d * (u * v) := by
        rw [← OrderedField.mul_assoc u d v, OrderedField.mul_comm u d, OrderedField.mul_assoc]
      have t3 : d * v * u = d * (u * v) := by
        rw [OrderedField.mul_assoc, OrderedField.mul_comm v u]
      rw [t1, t2, t3, neg_add_rev]
      let A := u * u
      let B := d * d * (v * v)
      let X := -(d * (u * v))
      change (A + X) + (X + B) = (A + B) + (X + X)
      rw [OrderedField.add_comm X B, OrderedField.add_assoc A X (B + X),
          ← OrderedField.add_assoc X B X, OrderedField.add_comm X B,
          OrderedField.add_assoc B X X, ← OrderedField.add_assoc A B (X + X)]
    have h2 : (v + d * u) * (v + d * u) = v * v + (d * d) * (u * u) + (d * (u * v) + d * (u * v)) := by
      rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
      have t1 : d * u * (d * u) = (d * d) * (u * u) := by
        rw [OrderedField.mul_assoc d u, ← OrderedField.mul_assoc u d u,
            OrderedField.mul_comm u d, OrderedField.mul_assoc d u u, ← OrderedField.mul_assoc]
      have t2 : v * (d * u) = d * (u * v) := by
        rw [← OrderedField.mul_assoc v d u, OrderedField.mul_comm v d,
            OrderedField.mul_assoc, OrderedField.mul_comm v u]
      have t3 : d * u * v = d * (u * v) := OrderedField.mul_assoc d u v
      rw [t1, t2, t3]
      let A := v * v
      let B := d * d * (u * u)
      let X := d * (u * v)
      change (A + X) + (X + B) = (A + B) + (X + X)
      rw [OrderedField.add_comm X B, OrderedField.add_assoc A X (B + X),
          ← OrderedField.add_assoc X B X, OrderedField.add_comm X B,
          OrderedField.add_assoc B X X, ← OrderedField.add_assoc A B (X + X)]
    rw [h1, h2]
    let P1 := u * u + d * d * (v * v)
    let P2 := v * v + d * d * (u * u)
    let K := d * (u * v) + d * (u * v)
    change (P1 + -K) + (P2 + K) = 1 + d * d
    have hcancel : (P1 + -K) + (P2 + K) = P1 + P2 := by
      rw [OrderedField.add_assoc P1 (-K) (P2 + K), ← OrderedField.add_assoc (-K) P2 K,
          OrderedField.add_comm (-K) P2, OrderedField.add_assoc P2 (-K) K,
          neg_add, add_zero]
    rw [hcancel]
    change (u * u + d * d * (v * v)) + (v * v + d * d * (u * u)) = 1 + d * d
    rw [OrderedField.add_assoc, ← OrderedField.add_assoc (d * d * (v * v)),
        OrderedField.add_comm (d * d * (v * v)) (v * v),
        OrderedField.add_assoc (v * v), ← OrderedField.add_assoc (u * u),
        hunit, OrderedField.add_comm (d * d * (v * v)) (d * d * (u * u)),
        ← OrderedField.left_distrib (d * d) (u * u) (v * v), hunit, mul_one]
  rw [hnorm]
  have h := OrderedField.add_le_add_left (sq_nonneg d) (1 : F)
  rw [add_zero] at h
  exact lt_of_lt_of_le zero_lt_one h

/-- **POLE-FREE PADÉ `[2/2]` DENOMINATOR**: `1 + |b1*x + b2*x^2| >= 1 > 0` everywhere. -/
theorem pade22_denom_ge_one (b1 b2 x : F) :
    1 ≤ 1 + absF (b1 * x + b2 * (x * x)) := by
  have h := OrderedField.add_le_add_left (absF_nonneg (b1 * x + b2 * (x * x))) (1 : F)
  rw [add_zero] at h
  exact h

/-- Smooth pole-free algebraic squash `psi(z) = z / (1 + |z|) ∈ (-1, 1)`. -/
def rationalSquash (z : F) : F :=
  z / (1 + absF z)

/-- **STRICT BOUNDS OF ALGEBRAIC `RationalSquash`**: `|z / (1 + |z|)| < 1` for all `z`. -/
theorem rational_squash_strict_bounds (z : F) :
    absF (rationalSquash z) < 1 := by
  unfold rationalSquash
  have hden_ge : 1 ≤ 1 + absF z := by
    have h := OrderedField.add_le_add_left (absF_nonneg z) (1 : F)
    rw [add_zero] at h
    exact h
  have hden_pos : 0 < 1 + absF z := lt_of_lt_of_le zero_lt_one hden_ge
  have hden_ne : 1 + absF z ≠ 0 := ne_of_gt hden_pos
  rw [absF_div hden_ne, absF_of_nonneg (le_of_lt hden_pos)]
  have hlt : absF z < 1 + absF z := by
    have h := add_lt_add_right (zero_lt_one (F := F)) (absF z)
    rw [OrderedField.zero_add] at h
    exact h
  exact div_lt_one_of_lt hlt hden_pos

/-- Exact zero preservation of `RationalSquash`: `psi(0) = 0`. -/
theorem rational_squash_zero : rationalSquash (0 : F) = 0 := by
  unfold rationalSquash
  rw [div_def, zero_mul]

end PhaseOperators

end ZenithUSMath.PhaseCoherence
