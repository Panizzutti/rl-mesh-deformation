## Robustness results

20 generated targets across 4 families, each evaluated at 162 and 642 source vertices, give 40 fits per method. Seeds were 10, 11, 12, 13, 14.

| Method | Failed | Fallbacks | Scored | Chamfer | Normal | P95 | Crossings | Folds | Min quality | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial sphere | 0 | 0 | 40 | 0.2035 | 0.3488 | 0.627 | 0 | 0 | 0.9761 | n/a |
| Aligned sphere | 0 | 0 | 40 | 0.0128 | 0.3918 | 0.1943 | 0 | 0 | 0.4952 | n/a |
| Surface | 14 | 0 | 40 | 0.004261 | 0.2502 | 0.07298 | 24.18 | 1.9 | 0.1908 | 6.363 |
| RL + refinement | 21 | 0 | 40 | 0.004571 | 0.2715 | 0.07427 | 91.08 | 3.825 | 0.0706 | 6.178 |
| Guarded surface | 0 | 0 | 40 | 0.001093 | 0.1553 | 0.0603 | 0 | 23.1 | 0.1882 | 8.329 |
| Guarded RL (1 match) | 0 | 0 | 40 | 0.001114 | 0.1561 | 0.06086 | 0 | 19.35 | 0.1744 | 8.196 |
| Guarded RL (3 matches) | 0 | 0 | 40 | 0.001141 | 0.1566 | 0.06148 | 0 | 20.12 | 0.1697 | 8.136 |

Failures include geometric failures, fallbacks and missing Chamfer scores. The scored column counts finite Chamfer values. Metric means include all finite measurements, even for failed fits. Chamfer is the symmetric mean squared distance. P95 is the 95th percentile of target-to-fit distances. Folds count edges with adjacent normals over 90° apart. Min quality averages the worst triangle quality per fit. Seconds exclude preparation and scoring. Preparation time for the two reference spheres was not measured.

The supplemental comparison measures the change from one matching decision to three with the same frozen policy and 12 proposal steps. The three-match variant recomputes correspondences at zero-based steps 0, 4 and 8. The one-match variant uses the first correspondences for all 12 steps.

Guarded surface rejected 108 refinement checkpoints across 40 runs. The share of runs with rejections was 25.0%.

Guarded surface returned the initialization in 3 of 40 final selections, the proposal in 0 and the refined mesh in 37.

Guarded RL (1 match) rejected 105 refinement checkpoints across 40 runs. The share of runs with rejections was 27.5%.

Guarded RL (1 match) discarded the proposal in 0 of 40 runs before refinement.

Guarded RL (1 match) returned the initialization in 1 of 40 final selections, the proposal in 0 and the refined mesh in 39.

Guarded RL (3 matches) rejected 109 refinement checkpoints across 40 runs. The share of runs with rejections was 27.5%.

Guarded RL (3 matches) discarded the proposal in 0 of 40 runs before refinement.

Guarded RL (3 matches) returned the initialization in 3 of 40 final selections, the proposal in 0 and the refined mesh in 37.

### Paired comparisons

| Candidate | Reference | Δ failure rate (pp) | Scored pairs | Δ Chamfer | Chamfer ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Guarded RL (1 match) | RL + refinement | -52.5 [-57.5, -50.0] | 40/40 | -0.003457 [-0.003922, -0.003024] | 0.244 [0.202, 0.289] |
| Guarded RL (1 match) | Guarded surface | +0.0 [+0.0, +0.0] | 40/40 | +2.076e-05 [-1.347e-05, +7.399e-05] | 1.019 [0.987, 1.065] |
| Guarded RL (3 matches) | Guarded RL (1 match) | +0.0 [+0.0, +0.0] | 40/40 | +2.677e-05 [+5.537e-06, +5.565e-05] | 1.024 [1.005, 1.046] |

Differences subtract the reference from the candidate. Failure changes use percentage points. Ratios divide the candidate’s mean Chamfer by the reference mean. Negative differences and ratios below one favor the candidate.

Each target averages its two resolutions. Chamfer uses only resolutions with finite scores for both methods. We weight available targets equally within families and families equally overall. A family without paired scores makes the comparison unavailable. Brackets give 95% percentile intervals from 5,000 bootstrap draws of targets within each family (seed 42), keeping resolutions and methods together. These intervals describe variation within this procedural challenge set. They do not establish performance on real scans.

### Failures and mean Chamfer by family and resolution

Each cell shows failures / runs followed by mean Chamfer.

| Family | Vertices | Surface | RL + refinement | Guarded surface | Guarded RL (1 match) | Guarded RL (3 matches) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| antlers | 162 | 0/5 · 0.002689 | 5/5 · 0.003727 | 0/5 · 0.0008749 | 0/5 · 0.0008733 | 0/5 · 0.0008844 |
| antlers | 642 | 5/5 · 0.003441 | 5/5 · 0.004451 | 0/5 · 0.0007271 | 0/5 · 0.0006859 | 0/5 · 0.0006802 |
| horseshoe | 162 | 0/5 · 0.008654 | 0/5 · 0.00876 | 0/5 · 0.0006151 | 0/5 · 0.0006233 | 0/5 · 0.0006412 |
| horseshoe | 642 | 5/5 · 0.007742 | 5/5 · 0.007441 | 0/5 · 0.0004353 | 0/5 · 0.0004395 | 0/5 · 0.0004374 |
| quadruped | 162 | 0/5 · 0.002726 | 0/5 · 0.002957 | 0/5 · 0.001358 | 0/5 · 0.001393 | 0/5 · 0.001698 |
| quadruped | 642 | 4/5 · 0.001501 | 5/5 · 0.00245 | 0/5 · 0.0008489 | 0/5 · 0.001012 | 0/5 · 0.0008465 |
| twisted star | 162 | 0/5 · 0.005292 | 0/5 · 0.00484 | 0/5 · 0.002786 | 0/5 · 0.002802 | 0/5 · 0.002837 |
| twisted star | 642 | 0/5 · 0.002044 | 1/5 · 0.001938 | 0/5 · 0.0011 | 0/5 · 0.001083 | 0/5 · 0.001101 |
| All | 162 | 0/20 · 0.00484 | 5/20 · 0.005071 | 0/20 · 0.001408 | 0/20 · 0.001423 | 0/20 · 0.001515 |
| All | 642 | 14/20 · 0.003682 | 16/20 · 0.00407 | 0/20 · 0.0007779 | 0/20 · 0.0008051 | 0/20 · 0.0007662 |
