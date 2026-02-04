from __future__ import annotations

"""
IL 数据采集脚本
目标：使用 CARLA API 的 autopilot + 少量规则触发，
在四个场景（Cones/Jaywalker/Trimma/Construction）下采集：
- vector_map (124 维)
- 未来 N 步的 ego 轨迹 (2N 维, 自车坐标系)
"""

import argparse
import math
import os
import time
from types import SimpleNamespace
from typing import List, Dict, Any

import numpy as np

import carla

from collector.utils.carla_utils import carla_sync_mode, get_ego_blueprint
from collector.scenarios.scenarios import (
    ConesScenario,
    JaywalkerScenario,
    TrimmaScenario,
    ConstructionLaneChangeScenario,
)

from collector.il.vector_map import build_vector_map, VECTOR_MAP_SIZE, _world_to_ego_coords


# ================================
# 传感器：碰撞检测
# ================================
class CollisionWatcher:
    def __init__(self, world: carla.World, ego: carla.Actor):
        self.world = world
        self.ego = ego
        self.has_collided = False
        self.sensor = None
        self._setup_sensor()

    def _setup_sensor(self):
        bp = self.world.get_blueprint_library().find("sensor.other.collision")
        self.sensor = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.ego)
        self.sensor.listen(self._on_collision)

    def _on_collision(self, event: carla.CollisionEvent):
        other = event.other_actor
        print(f"[Collision] ❌ EGO 与 {other.type_id} (id={other.id}) 发生碰撞")
        self.has_collided = True

    def destroy(self):
        if self.sensor and self.sensor.is_alive:
            self.sensor.stop()
            self.sensor.destroy()


# ================================
# 简单规则：强制变道触发器
# ================================
class LaneChangeTrigger:
    def __init__(self, tm: carla.TrafficManager, ego: carla.Actor, trigger_dist: float = 15.0):
        self.tm = tm
        self.ego = ego
        self.trigger_dist = trigger_dist
        self.triggered = False

    def try_force_lane_change(self, obstacles: List[carla.Actor]):
        """
        若前方近距离存在障碍物，则尝试强制变道（优先右侧，否则左侧）。
        """
        if self.triggered:
            return

        ego_tf = self.ego.get_transform()
        fwd = ego_tf.get_forward_vector()
        ego_loc = ego_tf.location
        amap = self.ego.get_world().get_map()
        ego_wp = amap.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if ego_wp is None:
            return

        # 找到最近的“前方障碍”
        nearest = None
        nearest_d = 1e9
        for obs in obstacles:
            if obs is None:
                continue
            try:
                loc = obs.get_location()
            except Exception:
                continue
            dx = loc.x - ego_loc.x
            dy = loc.y - ego_loc.y
            # 前方判定：与 ego 前向向量点积 > 0
            if dx * fwd.x + dy * fwd.y <= 0.0:
                continue
            d = math.hypot(dx, dy)
            if d < nearest_d:
                nearest_d = d
                nearest = obs

        if nearest is None or nearest_d > self.trigger_dist:
            return

        # 触发变道：优先右侧车道
        right_wp = ego_wp.get_right_lane()
        left_wp = ego_wp.get_left_lane()

        if right_wp and right_wp.lane_type == carla.LaneType.Driving:
            print("[Rule] 前方障碍近距离，触发向右变道")
            try:
                self.tm.force_lane_change(self.ego, True)
                self.triggered = True
            except Exception:
                pass
        elif left_wp and left_wp.lane_type == carla.LaneType.Driving:
            print("[Rule] 前方障碍近距离，触发向左变道")
            try:
                self.tm.force_lane_change(self.ego, False)
                self.triggered = True
            except Exception:
                pass


# ================================
# 场景构造器
# ================================
def make_scenario(name: str, world: carla.World, amap: carla.Map, tm_port: int):
    cfg = SimpleNamespace(tm_port=tm_port, enable_traffic_flow=True)
    if name == "cones":
        return ConesScenario(world, amap, cfg)
    if name == "jaywalker":
        return JaywalkerScenario(world, amap, cfg)
    if name == "trimma":
        return TrimmaScenario(world, amap, cfg)
    if name == "construction":
        return ConstructionLaneChangeScenario(world, amap, cfg)
    raise ValueError(f"未知场景: {name}")


# ================================
# 采集主逻辑
# ================================
def collect_one_episode(
    client: carla.Client,
    scenario_name: str,
    output_dir: str,
    max_steps: int,
    future_steps: int,
    tm_port: int,
    min_speed_to_keep: float = 0.2,
):
    world = client.get_world()
    amap = world.get_map()

    # ---- 创建场景 ----
    scenario = make_scenario(scenario_name, world, amap, tm_port)
    if not scenario.setup():
        print(f"[{scenario_name}] ❌ 场景初始化失败，跳过")
        scenario.cleanup()
        return

    # ---- 生成 Ego ----
    ego_bp = get_ego_blueprint(world)
    spawn_tf = scenario.get_spawn_transform()
    if spawn_tf is None:
        print(f"[{scenario_name}] ❌ 场景未提供 spawn transform")
        scenario.cleanup()
        return

    ego = world.try_spawn_actor(ego_bp, spawn_tf)
    if ego is None:
        spawn_tf.location.z += 0.5
        ego = world.try_spawn_actor(ego_bp, spawn_tf)
    if ego is None:
        print(f"[{scenario_name}] ❌ Ego 生成失败")
        scenario.cleanup()
        return

    # ---- Traffic Manager ----
    tm = client.get_trafficmanager(tm_port)
    try:
        tm.set_synchronous_mode(world.get_settings().synchronous_mode)
    except Exception:
        pass

    # ---- Ego autopilot ----
    ego.set_autopilot(True, tm_port)

    # ---- 碰撞监测 ----
    collision = CollisionWatcher(world, ego)

    # ---- 规则触发器 ----
    lane_trigger = LaneChangeTrigger(tm, ego, trigger_dist=15.0)

    # ---- 采集缓冲区 ----
    pending = []  # 每帧保存: {'vector_map': ..., 'ego_matrix': ...}
    positions = []  # 每帧 ego 位置 (world)
    records: List[Dict[str, Any]] = []

    # ---- 主循环 ----
    for step in range(max_steps):
        world.tick()

        if collision.has_collided:
            print(f"[{scenario_name}] 碰撞，停止本回合采集")
            break

        # Jaywalker 需要触发 + 逐帧更新
        if isinstance(scenario, JaywalkerScenario):
            scenario.check_and_trigger(ego.get_location())
            scenario.tick_update()

        # Cones / Construction：简单强制变道规则
        if isinstance(scenario, (ConesScenario, ConstructionLaneChangeScenario)):
            obstacles = []
            for a in scenario.get_obstacle_actors():
                if a is None:
                    continue
                # 只对静态障碍或行人触发（避免被周围车流误触发）
                if a.type_id.startswith("static.prop") or a.type_id.startswith("walker.pedestrian"):
                    obstacles.append(a)
            lane_trigger.try_force_lane_change(obstacles)

        # 当前 ego 状态
        ego_tf = ego.get_transform()
        ego_matrix = np.array(ego_tf.get_matrix())
        speed = ego.get_velocity().length()

        # 若 ego 几乎不动，可跳过（避免僵住的数据）
        if speed < min_speed_to_keep:
            continue

        # 采集 vector_map
        vector_map = build_vector_map(ego, world, amap)
        if vector_map.shape[0] != VECTOR_MAP_SIZE:
            print(f"[{scenario_name}] ⚠️ vector_map 维度异常: {vector_map.shape}")
            continue

        pending.append({
            "vector_map": vector_map,
            "ego_matrix": ego_matrix,
        })
        positions.append(ego_tf.location)

        # 当累计了足够的未来轨迹后，生成标签
        if len(positions) > future_steps:
            base = pending.pop(0)
            base_idx = len(positions) - future_steps - 1

            # 未来 N 步位置 → 转到当前 ego 坐标系
            future_xy = []
            for k in range(1, future_steps + 1):
                future_loc = positions[base_idx + k]
                future_world = np.array([future_loc.x, future_loc.y, future_loc.z], dtype=np.float32)
                future_ego = _world_to_ego_coords(future_world, base["ego_matrix"])[0]
                future_xy.append(future_ego[:2])

            traj = np.array(future_xy, dtype=np.float32).reshape(-1)  # [2N]

            records.append({
                "vector_map": base["vector_map"],
                "trajectory": traj,
            })

    # ---- 保存数据 ----
    if len(records) == 0:
        print(f"[{scenario_name}] ⚠️ 没有生成有效样本")
    else:
        os.makedirs(output_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"{scenario_name}_il_{ts}.npz")

        vecs = np.stack([r["vector_map"] for r in records], axis=0)
        trajs = np.stack([r["trajectory"] for r in records], axis=0)

        np.savez_compressed(out_path, vector_map=vecs, trajectory=trajs)
        print(f"[{scenario_name}] ✅ 保存 {len(records)} 条样本到 {out_path}")

    # ---- 清理 ----
    collision.destroy()
    if ego.is_alive:
        ego.set_autopilot(False)
        ego.destroy()
    scenario.cleanup()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--sync", action="store_true", default=True)
    parser.add_argument("--fixed-dt", type=float, default=0.05)
    parser.add_argument("--scenario", type=str, default="cones",
                        choices=["cones", "jaywalker", "trimma", "construction", "all"])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--future-steps", type=int, default=12)
    parser.add_argument("--out", type=str, default="agents/il_based/il_data")
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(5.0)
    world = client.get_world()

    # 同步模式（可选）
    with carla_sync_mode(client, world, enabled=args.sync, fixed_dt=args.fixed_dt):
        scenario_list = ["cones", "jaywalker", "trimma", "construction"] if args.scenario == "all" else [args.scenario]

        for s in scenario_list:
            for ep in range(args.episodes):
                print(f"\n=== Scenario: {s} | Episode {ep+1}/{args.episodes} ===")
                collect_one_episode(
                    client=client,
                    scenario_name=s,
                    output_dir=args.out,
                    max_steps=args.max_steps,
                    future_steps=args.future_steps,
                    tm_port=args.tm_port,
                )


if __name__ == "__main__":
    main()
