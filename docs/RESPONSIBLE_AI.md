# Responsible AI

The system watches people at work. That calls for clear limits on what it does and honest reporting
of what it cannot do.

## Fairness and bias

**Risk.** The decision depends on the detector's box. Persons far from the camera are small, their
boxes are relatively noisier, and persons with hidden legs get a foot point that is too high. If
errors concentrate on one area of the warehouse, the workers assigned there are treated unequally.

**What is measured here.** `pipeline/evaluate.py` reports precision, recall and false-positive rate
per distance slice (near, mid, far). On the synthetic test split:

| Slice | Precision | Recall | False-positive rate | Support |
|---|---|---|---|---|
| Near | 0.988 | 0.965 | 0.011 | 178 |
| Mid | 0.980 | 1.000 | 0.041 | 219 |
| Far | 1.000 | 1.000 | 0.000 | 83 |

The recall gap between slices is 0.035, and `tests/model_validation` fails the build when it
exceeds 0.10.

**What is not measured.** The data is simulated, and it only varies distance and leg occlusion. No
analysis by shift (day/night lighting), clothing, body size or camera has been done. The AAP
forklift detector was validated on one camera only. These are open items before any production
claim.

## Explainability

SHAP and LIME explain learned feature attributions; the walkway decision is a geometric rule, so it
is explained directly. Every decision returns the foot point, the signed distance to the nearest
allowed zone, the margin in pixels and a sentence such as
`foot point is 255.2px outside zone 0 (margin 28.0px)`. In AAP the evidence image shows the same
elements: the polygon, the person box and a dot at the feet. An EHS officer can check the decision
by eye.

The detector itself (YOLO) is not explained by this repository.

## Data privacy

- This service receives boxes and track IDs only: no images, no faces, no names.
- Track IDs are temporary tracker numbers, not identities.
- The repository contains no factory footage. `.gitignore` blocks video files, and the contribution
  rules forbid committing images with people.
- In AAP, processing stays on the edge box, only violation snapshots are stored, and access is
  restricted by role. A retention period for evidence images still has to be defined.

## Ethical implications

- **Purpose limitation.** The goal is preventing injuries. Alerts should feed coaching and layout
  improvements, not individual performance scoring.
- **Human in the loop.** An alert is a prompt for an EHS officer to look, not an automatic sanction.
- **Transparency.** Workers should be told which areas are monitored, what is detected and how
  long evidence is kept.
- **Known unfair outcomes.** Cleaning staff who are allowed outside the walkway are still flagged;
  people working at a desk outside the zone are flagged. Both need an exemption mechanism or zone
  design before alerts are used for anything beyond review.
- **Over-reliance.** Missing alerts do not prove compliance: occlusion, tracker failures and camera
  blind spots all hide violations.
