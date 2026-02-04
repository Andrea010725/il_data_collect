from __future__ import annotations

from typing import List, Tuple, Optional
import math
import numpy as np
import carla

# ================================
# Vector-Map 特征抽取工具
# 输入：CARLA world + ego
# 输出：长度 124 的一维向量
# ================================

# --- 动态物体区 ---
MAX_SURROUNDING_OBJECTS = 4
FEATURES_PER_OBJECT = 9  # 位置2 + 尺寸2 + 速度2 + 偏航1 + 类别1 + 有效位1
OBJECTS_BLOCK_SIZE = MAX_SURROUNDING_OBJECTS * FEATURES_PER_OBJECT

# --- 静态地图区 ---
MAX_MAP_ELEMENTS = 4
POINTS_PER_MAP_ELEMENT = 10
FEATURES_PER_MAP_ELEMENT = POINTS_PER_MAP_ELEMENT * 2 + 1 + 1  # 20 + class + mask = 22
MAP_BLOCK_SIZE = MAX_MAP_ELEMENTS * FEATURES_PER_MAP_ELEMENT

# --- 总长度 ---
VECTOR_MAP_SIZE = OBJECTS_BLOCK_SIZE + MAP_BLOCK_SIZE  # 124


def _world_to_ego_coords(points_world: np.ndarray, ego_matrix: np.ndarray, is_vector: bool = False) -> np.ndarray:
    """
    将世界坐标点/向量转换到自车坐标系。
    - points_world: [N,3]
    - ego_matrix: 4x4 (ego transform matrix)
    - is_vector: True 时只做旋转，不做平移
    """
    if points_world.ndim == 1:
        points_world = points_world.reshape(1, -1)

    ego_inv = np.linalg.inv(ego_matrix)
    if is_vector:
        # 向量不受平移影响
        ego_inv[0:3, 3] = 0.0

    points_h = np.hstack([points_world, np.ones((points_world.shape[0], 1))])
    ego_points_h = points_h @ ego_inv.T
    return ego_points_h[:, :3]


def _wps_to_ego_points(waypoints: List[carla.Waypoint],
                       ego_transform: carla.Transform,
                       boundary: Optional[str] = None) -> np.ndarray:
    """
    将 waypoint 列表转为自车坐标系下的点集（2D）。
    - boundary=None: 车道中心线
    - boundary='right': 车道右边界
    """
    points_world = []
    for wp in waypoints:
        loc = wp.transform.location
        if boundary == "right":
            loc = loc + wp.transform.get_right_vector() * (wp.lane_width * 0.5)
        points_world.append([loc.x, loc.y, loc.z])

    points_world = np.asarray(points_world, dtype=np.float32)
    ego_matrix = np.array(ego_transform.get_matrix())
    points_ego = _world_to_ego_coords(points_world, ego_matrix)
    return points_ego[:, :2]


def _sample_or_pad_points(points: np.ndarray, num_points: int) -> np.ndarray:
    """
    将点集采样或填充到固定数量。
    - 点少：用最后一个点重复填充
    - 点多：等距采样
    """
    if len(points) == num_points:
        return points
    if len(points) < num_points:
        pad = np.tile(points[-1], (num_points - len(points), 1))
        return np.vstack([points, pad])

    idx = np.linspace(0, len(points) - 1, num_points, dtype=int)
    return points[idx]


def _extract_map_elements(ego_transform: carla.Transform, amap: carla.Map) -> List[Tuple[str, np.ndarray]]:
    """
    提取自车周围的地图几何元素（车道线与边界）。
    返回 List[(element_type, points_ego)]
    """
    elements: List[Tuple[str, np.ndarray]] = []
    center_wp = amap.get_waypoint(ego_transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if center_wp is None:
        return elements

    # 从当前车道向左右扩展 2 条车道
    lane_offsets = [0, -1, 1, -2, 2]
    for offset in lane_offsets:
        wp = center_wp
        if offset < 0:
            for _ in range(abs(offset)):
                if wp is None:
                    break
                wp = wp.get_left_lane()
        elif offset > 0:
            for _ in range(offset):
                if wp is None:
                    break
                wp = wp.get_right_lane()

        if wp is None or wp.lane_type != carla.LaneType.Driving:
            continue

        # 车道中心线
        wps_center = wp.next_until_lane_end(20.0)
        if len(wps_center) > 1:
            points_center = _wps_to_ego_points(wps_center, ego_transform, boundary=None)
            elements.append(("lane_divider", points_center))

        # 车道右边界
        wps_boundary = wp.next_until_lane_end(20.0)
        if len(wps_boundary) > 1:
            points_boundary = _wps_to_ego_points(wps_boundary, ego_transform, boundary="right")
            elements.append(("road_boundary", points_boundary))

        if len(elements) >= MAX_MAP_ELEMENTS:
            break

    return elements


def build_vector_map(ego: carla.Actor, world: carla.World, amap: carla.Map,
                     detect_radius: float = 50.0) -> np.ndarray:
    """
    主入口：根据当前 ego 生成 vector_map (长度 124)。
    """
    vector_map = np.zeros(VECTOR_MAP_SIZE, dtype=np.float32)
    ego_tf = ego.get_transform()
    ego_matrix = np.array(ego_tf.get_matrix())

    # ====================
    # 1) 动态物体区
    # ====================
    actors = world.get_actors().filter("vehicle.*|walker.pedestrian.*")

    nearby = []
    for actor in actors:
        if actor.id == ego.id:
            continue
        if actor.get_location().distance(ego_tf.location) > detect_radius:
            continue
        nearby.append(actor)

    # 按距离排序
    nearby.sort(key=lambda a: a.get_location().distance(ego_tf.location))

    for i, actor in enumerate(nearby[:MAX_SURROUNDING_OBJECTS]):
        start = i * FEATURES_PER_OBJECT

        actor_tf = actor.get_transform()
        actor_loc = actor_tf.location
        actor_vel = actor.get_velocity()

        # 位置 (2) - 自车坐标
        pos_world = np.array([actor_loc.x, actor_loc.y, actor_loc.z], dtype=np.float32)
        pos_ego = _world_to_ego_coords(pos_world, ego_matrix)[0][:2]

        # 尺寸 (2) - length, width
        dims = np.array(
            [actor.bounding_box.extent.x * 2.0, actor.bounding_box.extent.y * 2.0],
            dtype=np.float32
        )

        # 速度 (2) - 自车坐标
        vel_world = np.array([actor_vel.x, actor_vel.y, actor_vel.z], dtype=np.float32)
        vel_ego = _world_to_ego_coords(vel_world, ego_matrix, is_vector=True)[0][:2]

        # 偏航角 (1) - 相对自车 yaw（归一化到 [-pi, pi]）
        dyaw = (actor_tf.rotation.yaw - ego_tf.rotation.yaw + 180.0) % 360.0 - 180.0
        yaw_rel = math.radians(dyaw)

        # 类别ID (1)
        class_id = 0.5 if "vehicle" in actor.type_id else 1.0

        # 有效位 (1)
        is_valid = 1.0

        features = np.concatenate([
            pos_ego,
            dims,
            vel_ego,
            np.array([yaw_rel, class_id, is_valid], dtype=np.float32)
        ]).astype(np.float32)

        vector_map[start:start + FEATURES_PER_OBJECT] = features

    # ====================
    # 2) 静态地图区
    # ====================
    map_elements = _extract_map_elements(ego_tf, amap)
    for i, (element_type, points) in enumerate(map_elements[:MAX_MAP_ELEMENTS]):
        start = OBJECTS_BLOCK_SIZE + i * FEATURES_PER_MAP_ELEMENT

        sampled = _sample_or_pad_points(points, POINTS_PER_MAP_ELEMENT)
        geom = sampled.flatten().astype(np.float32)

        class_id = 0.5 if element_type == "lane_divider" else 1.0
        is_valid = 1.0

        features = np.concatenate([geom, [class_id, is_valid]]).astype(np.float32)
        vector_map[start:start + FEATURES_PER_MAP_ELEMENT] = features

    return vector_map
