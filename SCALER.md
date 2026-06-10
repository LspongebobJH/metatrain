# The Scaler

This report explains how the `Scaler` works in metatrain, and — concretely — how
it is applied to **energy**, **forces**, and **stress** labels and predictions.

Source: [_base_scaler.py](src/metatrain/utils/scaler/_base_scaler.py),
[scaler.py](src/metatrain/utils/scaler/scaler.py),
[remove.py](src/metatrain/utils/scaler/remove.py).

---

## 1. What the scaler is for

The scaler normalizes targets so they have unit scale before the model learns
them. It computes a **standard deviation about zero** (root-mean-square, *not*
about the mean) for each target, then:

- during training, it **removes** the scale from the labels (divides), so the
  network learns normalized quantities;
- at evaluation, it **applies** the scale back to the predictions (multiplies),
  restoring physical units.

The mean is *not* subtracted, because the **composition / additive model** is
expected to have already removed the mean contribution. What remains is centered
near zero, so the RMS is the correct normalization.

---

## 2. The accumulated statistics: `N` and `Y2`

To compute a standard deviation about zero in a single streaming pass over the
training set, only two sufficient statistics are needed per target:

- **`N`** — the count of valid (non-masked, non-NaN) samples that contributed.
- **`Y2`** — the sum of squared target values.

Accumulated across all batches:

$$
N = \sum_{s} m_{s}, \qquad Y2 = \sum_{s} \left( m_{s}\, Y_{s} \right)^{2}
$$

where $Y_s$ is the value of sample $s$ and $m_s \in \{0,1\}$ is its mask (0 for
NaN / padded entries). See `_compute_N_and_Y2`
([_base_scaler.py:241](src/metatrain/utils/scaler/_base_scaler.py#L241)).

The scale is the RMS:

$$
\sigma = \sqrt{\frac{Y2}{N}} = \sqrt{\frac{\sum_{s} (m_s Y_s)^2}{\sum_{s} m_s}}
$$

computed in `fit`
([_base_scaler.py:472-476](src/metatrain/utils/scaler/_base_scaler.py#L472-L476)).

### Per-atom targets get a scale per atomic type

For per-atom quantities the statistics are split by atomic type $t$, so each
element gets its own scale:

$$
N_{t} = \sum_{s:\,\mathrm{type}(s)=t} m_{s}, \qquad
Y2_{t} = \sum_{s:\,\mathrm{type}(s)=t} (m_{s} Y_{s})^{2}, \qquad
\sigma_{t} = \sqrt{\frac{Y2_{t}}{N_{t}}}
$$

(For per-structure targets there is a single scale, stored under a sentinel
`atomic_type = -1`.)

---

## 3. How forces and stress are scaled

This is the key point. In metatrain, **forces and stress are not separate
targets** — they are stored as **gradients of the energy block**:

- forces  = `positions` gradient of energy ($F = -\partial E / \partial r$)
- stress / virial = `strain` gradient of energy ($\partial E / \partial \epsilon$)

The scaler computes **one scale from the energy values only** (energy is the
target whose `Y2`/`N` are accumulated). It then applies that **same scale** to
the energy and to **all of its gradients**. See the per-structure branch of
`forward`
([_base_scaler.py:662-701](src/metatrain/utils/scaler/_base_scaler.py#L662-L701)):

```python
# value
scaled_vals = scaled_vals * scales_block_values[0]          # apply
# ... or scaled_vals / scales_block_values[0]               # remove

# every gradient (forces, stress) scaled by the SAME factor
for parameter, gradient in output_block.gradients():
    scaled_gradient_vals = gradient.values * scales_block_values[0]   # apply
    # ... or  gradient.values / scales_block_values[0]                # remove
```

So if the fitted energy scale is $\sigma_E$:

| Quantity | Stored as            | Scaling (apply / remove)                       |
|----------|----------------------|------------------------------------------------|
| Energy   | block values         | $E \cdot \sigma_E$  /  $E / \sigma_E$          |
| Forces   | `positions` gradient | $F \cdot \sigma_E$  /  $F / \sigma_E$          |
| Stress   | `strain` gradient    | $S \cdot \sigma_E$  /  $S / \sigma_E$          |

Because forces and stress are derivatives of the energy, they share its units
(per length, per strain) and must be scaled by the **same** $\sigma_E$ to stay
physically consistent. The scaler never computes a separate force or stress
standard deviation.

> Note: gradient scaling is only implemented for **per-structure** energy
> targets. Gradients on **per-atom** targets raise `NotImplementedError`
> ([_base_scaler.py:734-738](src/metatrain/utils/scaler/_base_scaler.py#L734-L738)).
> The standard energy/forces/stress setup uses the per-structure energy block,
> so forces and stress are scaled through that block's gradients.

---

## 4. The per-atom averaging interaction

Before accumulation (and in the loss), targets are passed through
`average_by_num_atoms` ([per_atom.py](src/metatrain/utils/per_atom.py)). The
rule there determines which quantities are divided by the number of atoms before
the scale is computed:

- **Energy** and **virial/stress** — divided by the number of atoms (their
  sample labels have no `"atom"` key), so the energy scale $\sigma_E$ is an RMS
  of *per-atom* energies.
- **Forces** — *not* divided (their samples carry the `"atom"` key, already
  per-atom).

This means $\sigma_E$ is effectively a per-atom energy standard deviation, which
is the natural scale for both the energy and its gradients.

---

## 5. Two-level scaling: per-target and per-property

For multi-property targets there is a second correction on top of the per-target
scale:

1. `accumulate` + `fit` give the **per-target** scale $\sigma^{\text{target}}$
   (one number per block / atomic type).
2. `accumulate_per_property` removes that scale, then accumulates `per_property_N`
   / `per_property_Y2` on the residual; `fit_per_property` computes a
   per-property correction $\sigma^{\text{prop}}_{p}$.
3. The **full** scale stored in `self.scales` is the product
   ([_base_scaler.py:549-551](src/metatrain/utils/scaler/_base_scaler.py#L549-L551)):

$$
\sigma^{\text{full}}_{p} = \sigma^{\text{target}} \cdot \sigma^{\text{prop}}_{p}
$$

For single-property targets like a scalar **energy**, the per-property scale is
1 by definition, so the full scale is just $\sigma_E$.

---

## 6. End-to-end flow (energy + forces + stress)

**Fitting** ([scaler.py:145](src/metatrain/utils/scaler/scaler.py#L145) `train_model`):

1. Build a dataloader over the training set.
2. For each batch: remove additive (composition) contributions, then
   `average_by_num_atoms`.
3. `accumulate` the energy `N` and `Y2` (forces/stress, being gradients, do not
   contribute their own statistics).
4. In distributed runs, all-reduce `N` and `Y2` across ranks.
5. `fit` → $\sigma_E$; results saved into buffers.

**Training** ([pet/trainer.py](src/metatrain/pet/trainer.py)): labels have the
scale **removed** via `get_remove_scale_transform`
([remove.py:33](src/metatrain/utils/scaler/remove.py#L33)) — a collate-time
transform that divides energy, forces, and stress by $\sigma_E$. The network
thus regresses normalized targets, and the loss is computed in normalized space.

**Evaluation** ([pet/model.py:561-568](src/metatrain/pet/model.py#L561-L568)):
when `not self.training`, the model calls the scaler with `remove=False`,
multiplying predicted energy and its force/stress gradients by $\sigma_E$ to
return physical-unit predictions, before the additive model adds the mean back.

---

## 7. Robustness

Anywhere a scale would be `NaN` (e.g. a target with zero samples, giving
$0/0$), it is reset to `1.0`
([_base_scaler.py:483-488](src/metatrain/utils/scaler/_base_scaler.py#L483-L488),
[_base_scaler.py:554-557](src/metatrain/utils/scaler/_base_scaler.py#L554-L557)),
so training is never disrupted by a missing or degenerate target.

---

## Summary

- `N` = count of valid samples; `Y2` = sum of squared values; both accumulated
  over the training set per block (and per atomic type for per-atom targets).
- The scale is $\sigma = \sqrt{Y2 / N}$, a standard deviation about zero.
- Energy gets one scale $\sigma_E$ (a per-atom energy RMS).
- **Forces and stress are gradients of the energy block and are scaled by the
  same $\sigma_E$** — there is no separate force or stress standard deviation.
- Training divides labels (and their gradients) by $\sigma_E$; evaluation
  multiplies predictions back.
