import { planRoute } from '../strategies/planRoute.js';

/**
 * Execute a pick-and-place mission through the simulator's robot tools.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number, speedScale?: number }} [context]
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const initialTcp = tools.getEndEffectorPose().data.position;
  const { destination, objects, platforms } = env;
  const module = objects.find((object) => object.id === destination.targetObjectId);
  const platform = platforms.find((support) => support.id === destination.id);
  if (!module || !platform) {
    throw new Error('The target module or destination platform is missing.');
  }

  const [pickX, pickY, pickZ] = module.position;
  const [placeX, placeY] = destination.position;
  const height = module.size[2];
  const supportZ = platform.position[2] + platform.size[2] / 2;
  const placeZ = supportZ + height / 2;
  const clearanceZ = Math.max(pickZ, placeZ) + 2 * height;
  let approach = [pickX, pickY, clearanceZ];
  let pickPose = module;
  const scene = {
    obstacles: env.obstacles,
    workspace: env.workspace,
    clearanceZ,
    spacing: Math.max(...module.size),
  };

  function moveSafely(position, phase) {
    const fromJoints = tools.getJointPositions().data;
    const route = planRoute(tools, fromJoints, position, pickPose.yaw, scene);
    if (!route) {
      throw new Error(`${phase} has no collision-free route within the planning bounds.`);
    }

    for (const joints of route) {
      const move = tools.moveJoints(joints, { speedScale: context.speedScale ?? 1.0 });
      if (!move.ok) {
        throw new Error(`${phase} move failed (${move.code}): ${move.message}`);
      }
    }
  }

  moveSafely(approach, 'Approach');
  moveSafely(module.position, 'Grasp descent');
  let grasp = tools.closeGripper();
  let gripper = tools.inspectGripper().data;
  if (grasp.code === 'GRIPPER_SLIP_FAULT' && gripper.holdingObjectId === null) {
    const reopen = tools.openGripper();
    if (!reopen.ok || reopen.data.releasedObjectId !== null) {
      throw new Error(`Could not reopen the empty gripper after slip (${reopen.code}).`);
    }

    const observed = tools.getObjectPose(module.id);
    if (!observed.ok) {
      throw new Error(`Could not re-read the module after slip (${observed.code}).`);
    }
    pickPose = observed.data;
    const poseChanged = pickPose.yaw !== module.yaw ||
      pickPose.position.some((coordinate, axis) => coordinate !== module.position[axis]);
    if (poseChanged) {
      moveSafely(approach, 'Retry retreat');
      approach = [pickPose.position[0], pickPose.position[1], clearanceZ];
      moveSafely(approach, 'Retry approach');
      moveSafely(pickPose.position, 'Retry descent');
    }

    grasp = tools.closeGripper();
    gripper = tools.inspectGripper().data;
  }
  if (!grasp.ok || gripper.holdingObjectId !== module.id) {
    throw new Error(`Grasp failed (${grasp.code}): ${grasp.message ?? 'Target module is not held.'}`);
  }

  const held = tools.getObjectPose(module.id);
  if (!held.ok || !held.data.held) {
    throw new Error('Could not read the held module pose.');
  }
  // All placement waypoints keep the grasp yaw, so the measured offset stays fixed in world axes.
  const tcp = tools.getEndEffectorPose().data.position;
  const [offsetX, offsetY, offsetZ] = held.data.position.map((coordinate, axis) => coordinate - tcp[axis]);

  moveSafely(approach, 'Lift');
  moveSafely([placeX - offsetX, placeY - offsetY, clearanceZ], 'Transfer');
  moveSafely([placeX - offsetX, placeY - offsetY, placeZ - offsetZ], 'Placement descent');
  const release = tools.openGripper();
  if (!release.ok || release.data.releasedObjectId !== module.id) {
    throw new Error(`Release failed (${release.code}): ${release.message ?? 'Target module was not released.'}`);
  }

  const missionStatus = tools.getMissionStatus().data;
  if (!missionStatus.success) {
    throw new Error(missionStatus.reason);
  }

  return {
    controller: 'obstacle-aware-pick-and-place',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    initialTcp,
    missionStatus,
  };
}

export default runMission;
