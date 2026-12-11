const MAX_OBSTACLES = 8;
const MAX_WAYPOINTS = 192;
const MAX_SWEEP_CHECKS = 2500;

function obstacleBounds({ position, type, radius, height, size, yaw = 0 }) {
  const [x, y, z] = position;
  if (type === 'cylinder') {
    return { x, y, halfX: radius, halfY: radius, top: z + height / 2 };
  }
  const [width, depth, boxHeight] = size ?? [0.1, 0.1, 0.1];
  const cos = Math.abs(Math.cos(yaw));
  const sin = Math.abs(Math.sin(yaw));
  return {
    x,
    y,
    halfX: (cos * width + sin * depth) / 2,
    halfY: (sin * width + cos * depth) / 2,
    top: z + boxHeight / 2,
  };
}

function distance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function generateWaypoints(start, goal, { obstacles, workspace, clearanceZ, spacing }) {
  const points = [];
  const add = (x, y, z) => {
    if (x >= workspace.xMin && x <= workspace.xMax &&
        y >= workspace.yMin && y <= workspace.yMax &&
        z >= workspace.zMin && z <= workspace.zMax) {
      points.push([x, y, z]);
    }
  };

  const nearby = obstacles.map(obstacleBounds)
    .sort((a, b) => distance([a.x, a.y, clearanceZ], start) + distance([a.x, a.y, clearanceZ], goal)
      - distance([b.x, b.y, clearanceZ], start) - distance([b.x, b.y, clearanceZ], goal))
    .slice(0, MAX_OBSTACLES);
  for (const { x, y, halfX, halfY, top } of nearby) {
    const overheadZ = top + spacing;
    add(start[0], start[1], overheadZ);
    add(x, y, overheadZ);
    add(goal[0], goal[1], overheadZ);

    for (const z of [clearanceZ, clearanceZ + spacing, overheadZ]) {
      for (const padding of [spacing, 2 * spacing]) {
        for (const dx of [-halfX - padding, 0, halfX + padding]) {
          for (const dy of [-halfY - padding, 0, halfY + padding]) {
            if (dx !== 0 || dy !== 0) add(x + dx, y + dy, z);
          }
        }
      }
    }
  }

  return points
    .sort((a, b) => distance(start, a) + distance(a, goal) - distance(start, b) - distance(b, goal))
    .slice(0, MAX_WAYPOINTS);
}

/** Find a route of exact joint configurations without issuing motion commands. */
export function planRoute(tools, fromJoints, goal, yaw, scene) {
  const solve = (position, seedJoints) => {
    const ik = tools.solveIK({ position, yaw }, { seedJoints });
    return ik.ok ? ik.data.allSolutions.map(({ joints }) => joints) : [];
  };

  let remainingChecks = MAX_SWEEP_CHECKS;
  const canMove = (from, to) => {
    if (remainingChecks <= 0) return false;
    remainingChecks--;
    const sweep = tools.checkCollision({ fromJoints: from, toJoints: to });
    return sweep.ok && !sweep.data.colliding;
  };
  const direct = (from) => solve(goal, from).find((to) => canMove(from, to));
  const directGoal = direct(fromJoints);
  if (directGoal) return [directGoal];
  if (scene.obstacles.length === 0) return null;

  const start = tools.computeFK(fromJoints).data.tcp.position;
  const visited = new Set();
  const candidates = generateWaypoints(start, goal, scene)
    .flatMap((point) => solve(point, fromJoints))
    .filter((joints) => {
      const key = joints.map((joint) => joint.toFixed(6)).join(',');
      if (visited.has(key)) return false;
      visited.add(key);
      const pose = tools.checkCollision(joints);
      return pose.ok && !pose.data.colliding;
    });

  // Search all reachable configurations at each hop, retaining the exact joints on each edge.
  const queue = [{ joints: fromJoints, route: [] }];
  const reached = new Set();
  for (let index = 0; index < queue.length && remainingChecks > 0; index++) {
    const { joints, route } = queue[index];
    for (const candidate of candidates) {
      if (remainingChecks <= 0) break;
      if (reached.has(candidate) || !canMove(joints, candidate)) continue;
      reached.add(candidate);
      const nextRoute = [...route, candidate];
      const goalJoints = direct(candidate);
      if (goalJoints) return [...nextRoute, goalJoints];
      queue.push({ joints: candidate, route: nextRoute });
    }
  }
  return null;
}
