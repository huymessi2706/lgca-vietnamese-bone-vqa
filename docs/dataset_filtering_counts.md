# Dataset filtering-step sample counts

Bone_SaigonOTH_NNHLT_v1.0. These counts correspond exactly to the numbers
reported in the paper's Dataset Construction, Data-Leakage Audit, and
Parameter-Matched Control sections; they are given here so that a reader
with access to equivalent clinical records can verify the pipeline
produces the same sample counts at each step, without needing the
records themselves.

## Raw-to-filtered pipeline (both splits start from the same pool)

| Step | Count |
|---|---|
| Raw de-identified clinical records | 12,014 |
| After filtering (non-empty confirmed diagnosis, non-empty documented treatment, ≥1 verified-loadable image) | 7,263 |

## Original split (Table I/II, external-competitor comparison)

| Step | Count |
|---|---|
| Train / Validation / Test question–answer pairs | 6,807 / 704 / 1,287 |
| Test-set samples flagged by leakage audit (≥85% answer-in-question containment) | 295 (22.92%) |
| Test-set leakage-audited clean subset | 992 |

This split's raw patient-to-split assignment data is no longer available
(Section "Parameter-Matched Control" of the paper); it cannot be
regenerated from `data_prep/` alone.

## Reconstructed split (all ablation and parameter-matched tables)

| Step | Count |
|---|---|
| Train / Validation / Test question–answer pairs | 6,807 / 704 / 1,287 |
| Test-set samples flagged by leakage audit (same criterion, re-applied) | 230 (17.87%) |
| Test-set leakage-audited clean subset | 1,057 |

The two splits are not numerically interchangeable: they assign patients
to train/validation/test differently, so a given leakage count or clean
subset differs between them even though the raw pool and construction
procedure are the same. See the paper's Dataset Construction and
Parameter-Matched Control sections for why both splits appear in this
work, and `metrics/leakage_audit.py` for the exact leakage criterion.
