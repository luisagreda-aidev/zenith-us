import ZenithUSMath.OrderedField

/-!
# ZenithUSMath.UltrasoundPhysics

Formally verified physical operators tailored to diagnostic medical ultrasound:
1. **2D Anisotropic SRAD / Perona-Malik Discrete Maximum Principle** with distinct
   axial (`lz`) and lateral (`lx`) step sizes satisfying `lz*(gN+gS) + lx*(gW+gE) ≤ 1`
   (e.g. `lz + lx ≤ 1/2` and `g ∈ [0, 1]`), certifying zero artificial bright ringing.
2. **Exact TGC / Gain-Offset Annihilation** in the discrete 2D Laplacian high-frequency
   microcalcification skip (`laplacian_hf_tgc_invariant`).
3. **Zero-Unfold 2D Tropical Mathematical Morphology**: exact TGC gain-offset shift
   equivariance for dilation and erosion, exact TGC invariance of the morphological
   gradient `dilation - erosion`, and 1-Lipschitz speckle noise stability.
4. **Horizontal Mirror (`Z_2`) Equivariance**: physically faithful array symmetry
   (preserving axial depth physics, unlike `D_4` 90° rotation).
-/

namespace ZenithUSMath.UltrasoundPhysics

open ZenithUSMath

section PhysicsOperators

variable {F : Type} [OrderedField F]

def listSum : List F → F
  | [] => 0
  | x :: xs => x + listSum xs

/-- Shifting every pixel in a patch by scanner TGC constant `c` shifts `listSum` by `n * c`. -/
theorem list_sum_add_const (xs : List F) (c : F) :
    listSum (xs.map (· + c)) = listSum xs + ofNatF xs.length * c := by
  induction xs with
  | nil =>
    simp only [List.map, listSum, List.length, ofNatF]
    rw [zero_mul, add_zero]
  | cons a rest ih =>
    simp only [List.map, listSum, List.length, ofNatF]
    rw [ih, right_distrib, OrderedField.one_mul]
    rw [OrderedField.add_assoc a c, ← OrderedField.add_assoc c (listSum rest),
        OrderedField.add_comm c (listSum rest), OrderedField.add_assoc (listSum rest) c,
        ← OrderedField.add_assoc a (listSum rest), OrderedField.add_comm c (ofNatF rest.length * c)]

/-- **EXACT TGC / GAIN-OFFSET ANNIHILATION IN LAPLACIAN HIGH-FREQUENCY SKIP**:
    For any nonempty local patch `ws` (`ws.length > 0`) and arbitrary additive log-gain
    offset `c`, `(x + c) - avg(ws + c) = x - avg(ws)`. -/
theorem laplacian_hf_tgc_invariant (x c : F) (ws : List F) (hpos : 0 < ws.length) :
    (x + c) - (listSum (ws.map (· + c)) / ofNatF ws.length) =
      x - (listSum ws / ofNatF ws.length) := by
  have hne : ofNatF (F := F) ws.length ≠ 0 := ofNatF_ne_zero hpos
  rw [list_sum_add_const, div_def, right_distrib, ← div_def,
      OrderedField.mul_comm (ofNatF ws.length) c, OrderedField.mul_assoc c (ofNatF ws.length),
      OrderedField.mul_inv_cancel _ hne, mul_one]
  rw [sub_def, sub_def, neg_add_rev,
      OrderedField.add_assoc x c, OrderedField.add_comm (-(listSum ws / ofNatF ws.length)) (-c),
      ← OrderedField.add_assoc c (-c), OrderedField.add_neg, OrderedField.zero_add]

private theorem add_pair_comm (a b c d : F) :
    (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [OrderedField.add_assoc a b (c + d), ← OrderedField.add_assoc b c d,
      OrderedField.add_comm b c, OrderedField.add_assoc c b d,
      ← OrderedField.add_assoc a c (b + d)]

/-- **2D ANISOTROPIC SRAD / PERONA-MALIK DISCRETE MAXIMUM PRINCIPLE**:
    With distinct axial step `lz >= 0`, lateral step `lx >= 0`, edge conductances
    `gN, gS, gW, gE >= 0`, and anisotropic CFL condition
    `lz * (gN + gS) + lx * (gW + gE) <= 1`, the 2D anisotropic update
    `u' = uC + lz*(gN*(uN-uC) + gS*(uS-uC)) + lx*(gW*(uW-uC) + gE*(uE-uC))`
    stays strictly within `[lo, hi]` whenever all 5 stencil pixels lie in `[lo, hi]`.
    Certifies ZERO artificial hyper-echoic overshoot or ringing. -/
theorem srad_anisotropic_2d_max_principle
    {lo hi uC uN uS uW uE lz lx gN gS gW gE : F}
    (hC_lo : lo ≤ uC) (hN_lo : lo ≤ uN) (hS_lo : lo ≤ uS) (hW_lo : lo ≤ uW) (hE_lo : lo ≤ uE)
    (hC_hi : uC ≤ hi) (hN_hi : uN ≤ hi) (hS_hi : uS ≤ hi) (hW_hi : uW ≤ hi) (hE_hi : uE ≤ hi)
    (hlz : 0 ≤ lz) (hlx : 0 ≤ lx)
    (hgN : 0 ≤ gN) (hgS : 0 ≤ gS) (hgW : 0 ≤ gW) (hgE : 0 ≤ gE)
    (hcfl : lz * (gN + gS) + lx * (gW + gE) ≤ 1) :
    let u' := uC + (lz * (gN * (uN - uC) + gS * (uS - uC)) +
                    lx * (gW * (uW - uC) + gE * (uE - uC)))
    lo ≤ u' ∧ u' ≤ hi := by
  intro u'
  let wN := lz * gN
  let wS := lz * gS
  let wW := lx * gW
  let wE := lx * gE
  let wTot := (wN + wS) + (wW + wE)
  let wC := 1 - wTot
  have hwN : 0 ≤ wN := OrderedField.mul_nonneg hlz hgN
  have hwS : 0 ≤ wS := OrderedField.mul_nonneg hlz hgS
  have hwW : 0 ≤ wW := OrderedField.mul_nonneg hlx hgW
  have hwE : 0 ≤ wE := OrderedField.mul_nonneg hlx hgE
  have hwTot_le : wTot ≤ 1 := by
    change (lz * gN + lz * gS) + (lx * gW + lx * gE) ≤ 1
    rw [← OrderedField.left_distrib lz gN gS, ← OrderedField.left_distrib lx gW gE]
    exact hcfl
  have hwC : 0 ≤ wC := sub_nonneg hwTot_le
  have hrew : u' = wC * uC + ((wN * uN + wS * uS) + (wW * uW + wE * uE)) := by
    have hax : lz * (gN * (uN - uC) + gS * (uS - uC)) =
        (wN * uN + wS * uS) + (-(wN * uC) + -(wS * uC)) := by
      change lz * (gN * (uN - uC) + gS * (uS - uC)) =
        (lz * gN * uN + lz * gS * uS) + (-(lz * gN * uC) + -(lz * gS * uC))
      rw [OrderedField.left_distrib lz, ← OrderedField.mul_assoc lz gN,
          ← OrderedField.mul_assoc lz gS, sub_def, sub_def,
          OrderedField.left_distrib (lz * gN), OrderedField.left_distrib (lz * gS),
          mul_neg, mul_neg]
      exact add_pair_comm (lz * gN * uN) (-(lz * gN * uC)) (lz * gS * uS) (-(lz * gS * uC))
    have hlat : lx * (gW * (uW - uC) + gE * (uE - uC)) =
        (wW * uW + wE * uE) + (-(wW * uC) + -(wE * uC)) := by
      change lx * (gW * (uW - uC) + gE * (uE - uC)) =
        (lx * gW * uW + lx * gE * uE) + (-(lx * gW * uC) + -(lx * gE * uC))
      rw [OrderedField.left_distrib lx, ← OrderedField.mul_assoc lx gW,
          ← OrderedField.mul_assoc lx gE, sub_def, sub_def,
          OrderedField.left_distrib (lx * gW), OrderedField.left_distrib (lx * gE),
          mul_neg, mul_neg]
      exact add_pair_comm (lx * gW * uW) (-(lx * gW * uC)) (lx * gE * uE) (-(lx * gE * uC))
    have hwc : wC * uC = uC + ((-(wN * uC) + -(wS * uC)) + (-(wW * uC) + -(wE * uC))) := by
      change (1 - ((wN + wS) + (wW + wE))) * uC =
        uC + ((-(wN * uC) + -(wS * uC)) + (-(wW * uC) + -(wE * uC)))
      rw [sub_def, right_distrib, OrderedField.one_mul, neg_mul,
          right_distrib, right_distrib, right_distrib,
          neg_add_rev, neg_add_rev, neg_add_rev]
    change uC + (lz * (gN * (uN - uC) + gS * (uS - uC)) +
                 lx * (gW * (uW - uC) + gE * (uE - uC))) =
           wC * uC + ((wN * uN + wS * uS) + (wW * uW + wE * uE))
    rw [hax, hlat, hwc,
        add_pair_comm (wN * uN + wS * uS) (-(wN * uC) + -(wS * uC))
                      (wW * uW + wE * uE) (-(wW * uC) + -(wE * uC)),
        OrderedField.add_comm ((wN * uN + wS * uS) + (wW * uW + wE * uE))
                              ((-(wN * uC) + -(wS * uC)) + (-(wW * uC) + -(wE * uC))),
        ← OrderedField.add_assoc uC]
  have hsum_w : wC + ((wN + wS) + (wW + wE)) = 1 := by
    change (1 - wTot) + wTot = 1
    rw [sub_def, OrderedField.add_assoc, neg_add, add_zero]
  have hlo : lo ≤ u' := by
    rw [hrew]
    have h1 : wC * lo ≤ wC * uC := mul_le_mul_of_nonneg_left hC_lo hwC
    have h2 : wN * lo ≤ wN * uN := mul_le_mul_of_nonneg_left hN_lo hwN
    have h3 : wS * lo ≤ wS * uS := mul_le_mul_of_nonneg_left hS_lo hwS
    have h4 : wW * lo ≤ wW * uW := mul_le_mul_of_nonneg_left hW_lo hwW
    have h5 : wE * lo ≤ wE * uE := mul_le_mul_of_nonneg_left hE_lo hwE
    have hsum_lo := add_le_add h1 (add_le_add (add_le_add h2 h3) (add_le_add h4 h5))
    have hcollapse : wC * lo + ((wN * lo + wS * lo) + (wW * lo + wE * lo)) = lo := by
      rw [← right_distrib wN wS lo, ← right_distrib wW wE lo,
          ← right_distrib (wN + wS) (wW + wE) lo,
          ← right_distrib wC ((wN + wS) + (wW + wE)) lo,
          hsum_w, OrderedField.one_mul]
    rw [hcollapse] at hsum_lo
    exact hsum_lo
  have hhi : u' ≤ hi := by
    rw [hrew]
    have h1 : wC * uC ≤ wC * hi := mul_le_mul_of_nonneg_left hC_hi hwC
    have h2 : wN * uN ≤ wN * hi := mul_le_mul_of_nonneg_left hN_hi hwN
    have h3 : wS * uS ≤ wS * hi := mul_le_mul_of_nonneg_left hS_hi hwS
    have h4 : wW * uW ≤ wW * hi := mul_le_mul_of_nonneg_left hW_hi hwW
    have h5 : wE * uE ≤ wE * hi := mul_le_mul_of_nonneg_left hE_hi hwE
    have hsum_hi := add_le_add h1 (add_le_add (add_le_add h2 h3) (add_le_add h4 h5))
    have hcollapse : wC * hi + ((wN * hi + wS * hi) + (wW * hi + wE * hi)) = hi := by
      rw [← right_distrib wN wS hi, ← right_distrib wW wE hi,
          ← right_distrib (wN + wS) (wW + wE) hi,
          ← right_distrib wC ((wN + wS) + (wW + wE)) hi,
          hsum_w, OrderedField.one_mul]
    rw [hcollapse] at hsum_hi
    exact hsum_hi
  exact ⟨hlo, hhi⟩

/-- **TROPICAL DILATION SHIFT EQUIVARIANCE** (log-gain / TGC drift `+c`). -/
theorem tropical_2d_dilation_shift_equivariant (a b s1 s2 c : F) :
    maxF ((a + c) + s1) ((b + c) + s2) = maxF (a + s1) (b + s2) + c := by
  have h1 : (a + c) + s1 = (a + s1) + c := by
    rw [OrderedField.add_assoc, OrderedField.add_comm c s1, ← OrderedField.add_assoc]
  have h2 : (b + c) + s2 = (b + s2) + c := by
    rw [OrderedField.add_assoc, OrderedField.add_comm c s2, ← OrderedField.add_assoc]
  rw [h1, h2]
  unfold maxF
  by_cases h : a + s1 ≤ b + s2
  · have hc : (a + s1) + c ≤ (b + s2) + c := add_le_add_right h c
    simp [h, hc]
  · have hc : ¬ ((a + s1) + c ≤ (b + s2) + c) := by
      intro hle
      have hback := add_le_add_right hle (-c)
      rw [OrderedField.add_assoc, OrderedField.add_neg, add_zero,
          OrderedField.add_assoc, OrderedField.add_neg, add_zero] at hback
      exact h hback
    simp [h, hc]

/-- **TROPICAL EROSION SHIFT EQUIVARIANCE** (log-gain / TGC drift `+c`). -/
theorem tropical_2d_erosion_shift_equivariant (a b s1 s2 c : F) :
    minF ((a + c) - s1) ((b + c) - s2) = minF (a - s1) (b - s2) + c := by
  have h1 : (a + c) - s1 = (a - s1) + c := by
    rw [sub_def, sub_def, OrderedField.add_assoc, OrderedField.add_comm c (-s1),
        ← OrderedField.add_assoc]
  have h2 : (b + c) - s2 = (b - s2) + c := by
    rw [sub_def, sub_def, OrderedField.add_assoc, OrderedField.add_comm c (-s2),
        ← OrderedField.add_assoc]
  rw [h1, h2]
  unfold minF
  by_cases h : a - s1 ≤ b - s2
  · have hc : (a - s1) + c ≤ (b - s2) + c := add_le_add_right h c
    simp [h, hc]
  · have hc : ¬ ((a - s1) + c ≤ (b - s2) + c) := by
      intro hle
      have hback := add_le_add_right hle (-c)
      rw [OrderedField.add_assoc, OrderedField.add_neg, add_zero,
          OrderedField.add_assoc, OrderedField.add_neg, add_zero] at hback
      exact h hback
    simp [h, hc]

/-- **EXACT TGC / SCANNER GAIN-OFFSET INVARIANCE OF TROPICAL MORPHOLOGICAL GRADIENT**:
    `dil(x + c) - ero(x + c) = dil(x) - ero(x)` identically for all log-gain shifts `c`. -/
theorem tropical_2d_morph_gradient_tgc_invariant (a b s1 s2 c : F) :
    maxF ((a + c) + s1) ((b + c) + s2) - minF ((a + c) - s1) ((b + c) - s2) =
      maxF (a + s1) (b + s2) - minF (a - s1) (b - s2) := by
  rw [tropical_2d_dilation_shift_equivariant, tropical_2d_erosion_shift_equivariant]
  let D := maxF (a + s1) (b + s2)
  let E := minF (a - s1) (b - s2)
  change (D + c) - (E + c) = D - E
  rw [sub_def, sub_def, neg_add_rev, OrderedField.add_assoc D c,
      OrderedField.add_comm (-E) (-c), ← OrderedField.add_assoc c (-c),
      OrderedField.add_neg, OrderedField.zero_add]

/-- **1-LIPSCHITZ SPECKLE STABILITY OF TROPICAL DILATION**:
    `|max(a1+s1, b1+s2) - max(a2+s1, b2+s2)| <= max(|a1-a2|, |b1-b2|)`. -/
theorem tropical_2d_dilation_lipschitz_one (a1 a2 b1 b2 s1 s2 : F) :
    absF (maxF (a1 + s1) (b1 + s2) - maxF (a2 + s1) (b2 + s2)) ≤
      maxF (absF (a1 - a2)) (absF (b1 - b2)) := by
  let d := maxF (absF (a1 - a2)) (absF (b1 - b2))
  have ha : absF (a1 - a2) ≤ d := le_maxF_left _ _
  have hb : absF (b1 - b2) ≤ d := le_maxF_right _ _
  have ha_bounds := absF_le_iff.mp ha
  have hb_bounds := absF_le_iff.mp hb
  have hsub_le : ∀ x y e : F, x - y ≤ e → x ≤ y + e := by
    intro x y e h
    have h1 := add_le_add_right h y
    rw [sub_def, OrderedField.add_assoc, OrderedField.add_comm (-y) y,
        OrderedField.add_neg, add_zero, OrderedField.add_comm e y] at h1
    exact h1
  have hneg_le : ∀ x y e : F, -e ≤ x - y → y ≤ x + e := by
    intro x y e h
    have h1 := add_le_add_right h (y + e)
    rw [← OrderedField.add_assoc (-e) y e, OrderedField.add_comm (-e) y,
        OrderedField.add_assoc y (-e) e, neg_add, add_zero] at h1
    have h2 : (x - y) + (y + e) = x + e := by
      rw [sub_def, OrderedField.add_assoc x (-y) (y + e), ← OrderedField.add_assoc (-y) y e,
          neg_add, OrderedField.zero_add]
    rw [h2] at h1
    exact h1
  have ha12 : a1 ≤ a2 + d := hsub_le a1 a2 d ha_bounds.2
  have hb12 : b1 ≤ b2 + d := hsub_le b1 b2 d hb_bounds.2
  have ha21 : a2 ≤ a1 + d := hneg_le a1 a2 d ha_bounds.1
  have hb21 : b2 ≤ b1 + d := hneg_le b1 b2 d hb_bounds.1
  have hup : maxF (a1 + s1) (b1 + s2) ≤ maxF (a2 + s1) (b2 + s2) + d := by
    apply maxF_le
    · have h1 := add_le_add_right ha12 s1
      rw [OrderedField.add_assoc, OrderedField.add_comm d s1, ← OrderedField.add_assoc] at h1
      exact OrderedField.le_trans h1 (add_le_add_right (le_maxF_left (a2 + s1) (b2 + s2)) d)
    · have h2 := add_le_add_right hb12 s2
      rw [OrderedField.add_assoc, OrderedField.add_comm d s2, ← OrderedField.add_assoc] at h2
      exact OrderedField.le_trans h2 (add_le_add_right (le_maxF_right (a2 + s1) (b2 + s2)) d)
  have hdn : maxF (a2 + s1) (b2 + s2) ≤ maxF (a1 + s1) (b1 + s2) + d := by
    apply maxF_le
    · have h1 := add_le_add_right ha21 s1
      rw [OrderedField.add_assoc, OrderedField.add_comm d s1, ← OrderedField.add_assoc] at h1
      exact OrderedField.le_trans h1 (add_le_add_right (le_maxF_left (a1 + s1) (b1 + s2)) d)
    · have h2 := add_le_add_right hb21 s2
      rw [OrderedField.add_assoc, OrderedField.add_comm d s2, ← OrderedField.add_assoc] at h2
      exact OrderedField.le_trans h2 (add_le_add_right (le_maxF_right (a1 + s1) (b1 + s2)) d)
  rw [absF_le_iff]
  constructor
  · have h0 := add_le_add_right hdn (-(maxF (a2 + s1) (b2 + s2)))
    rw [OrderedField.add_neg] at h0
    have h1 := add_le_add_right h0 (-d)
    rw [OrderedField.zero_add] at h1
    have h2 : maxF (a1 + s1) (b1 + s2) + d + -(maxF (a2 + s1) (b2 + s2)) + (-d) =
              maxF (a1 + s1) (b1 + s2) - maxF (a2 + s1) (b2 + s2) := by
      let A := maxF (a1 + s1) (b1 + s2)
      let B := maxF (a2 + s1) (b2 + s2)
      change A + d + -B + -d = A - B
      rw [OrderedField.add_assoc (A + d) (-B) (-d), OrderedField.add_comm (-B) (-d),
          ← OrderedField.add_assoc (A + d) (-d) (-B),
          OrderedField.add_assoc A d (-d), OrderedField.add_neg, add_zero, ← sub_def]
    rw [h2] at h1
    exact h1
  · have h0 := add_le_add_right hup (-(maxF (a2 + s1) (b2 + s2)))
    rw [OrderedField.add_comm (maxF (a2 + s1) (b2 + s2)) d,
        OrderedField.add_assoc d, OrderedField.add_neg, add_zero, ← sub_def] at h0
    exact h0

/-- **EXACT HORIZONTAL MIRROR (`Z_2`) INVOLUTION** for linear/curvilinear ultrasound arrays. -/
def mirrorPair {α : Type} (p : α × α) : α × α := (p.2, p.1)

theorem z2_mirror_involution {α : Type} (p : α × α) :
    mirrorPair (mirrorPair p) = p := rfl

/-- Symmetrizing any operator `f` over horizontal mirror orbit `{id, mirror}` is strictly
    `Z_2`-equivariant without conflating axial depth with lateral width. -/
theorem z2_orbit_symmetrize_equivariant (f : F × F → F × F) (p : F × F) :
    let sym (q : F × F) : F × F :=
      ((f q).1 + (mirrorPair (f (mirrorPair q))).1,
       (f q).2 + (mirrorPair (f (mirrorPair q))).2)
    sym (mirrorPair p) = mirrorPair (sym p) := by
  dsimp only [mirrorPair]
  apply Prod.ext
  · exact OrderedField.add_comm _ _
  · exact OrderedField.add_comm _ _

end PhysicsOperators

end ZenithUSMath.UltrasoundPhysics
