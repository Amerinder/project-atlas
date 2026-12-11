# Level 1 engineering answers

## 1. Language and routing approach

I used JavaScript in the existing `js-module` configuration. The controller reads the module, station, and obstacle geometry at runtime and tries a direct joint-space move for each stage. If that move is blocked, it generates overhead and lateral waypoints from the obstacle bounds and searches them in a deterministic order, trying alternate inverse-kinematics solutions and sweeping each candidate segment.

## 2. Physical limits and swept collisions

Swept collision checking mattered most because an arm link or the carried module can hit an obstacle even when both endpoints are clear. The controller executes the exact joint configurations it checked and plans the lift and transfer after grasping so the simulator includes the held module. It approaches top-down and derives the release height from the destination platform surface and half the module height.

## 3. Fault and uncertainty recovery

The seed-77 log recorded `GRIPPER_SLIP_FAULT` on the first close. The controller confirmed the gripper was empty, reopened it, re-read the module pose, and retried once at the same pose because the reading was unchanged. The controller uses the sensed center directly for pickup and starts the transfer only after `inspectGripper()` confirms it holds `EM-01`. Once held, the public pose reading gives the module-to-gripper offset for placement compensation, and the run reported zero XY and Z placement error.

## 4. Custom scenario and verification

`obstacle_staggered_gate.json` places a rotated partition and a staggered cylindrical post between offset stations at different heights. The seed-42 CLI run passed with zero collisions and zero constraint violations. A narrow, winding passage could still defeat the planner if the generated waypoints miss it or the sweep budget runs out. I ran `soak_test_fault` in the dashboard and verified that the controller recovered from the initial gripper failure and successfully placed the energy module.
