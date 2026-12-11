# Level 2 Engineering Questionnaire

## 1. Black Box Design

I chose a single [Markdown handover](../black-box/handover.md) because it persists on disk, is easy to read, can be version-controlled, and requires no extra dependencies. It reconciles all seven shift records and contains 37 verified relative link references.

## 2. Contradictions Caught

Shift Alpha’s 0.28 m partition height was outdated after [MC-412](../../assessment/level-02/shift-records/04_maintenance_change_order.txt) raised it to 0.42 m, the height used in [the fault scenario](../../scenarios/public/soak_test_fault.json). [REC-02](../../assessment/level-02/shift-records/02_experiment_speed_cap.json) inferred a 0.80 speed cap from a failed run at 1.2, but the rejection message and [robot model](../../packages/robot-model/index.js#L110) both give 1.0 as the maximum.

## 3. Optimization Hypothesis & Result

I targeted time spent moving the arm and raised the [controller’s default `speedScale`](../controller/missionController.js#L42) from 0.7 to 1.0 while keeping the same joint targets. In the matched CLI benchmark, average simulated cycle time fell from 6.3990 s to 5.5475 s, a 13.31% improvement, with all 12 runs passing at seeds 100 and 101 and zero collisions or constraint violations. Average joint travel stayed at 12.0084 rad and average command count stayed at 8.17. The reported average TCP path changed from 1.8546 m to 1.8545 m because [the simulator samples shorter moves at fewer points](../../packages/simulation-engine/index.js#L619), while the joint paths stayed the same.

## 4. Trade-Offs & Continuity

The change uses the full permitted simulator speed and acceleration scale while preserving joint trajectories and geometric clearance. The lowest reported clearance was 0.0000 m at the simulator’s reporting precision, with zero recorded collisions, and physical robot safety remains unverified. The AI-assisted continuity review correctly identified the operating limits, historical corrections, slip recovery, and implementation files. It flagged outdated speed-default and next-step information, which I updated in the handover.
