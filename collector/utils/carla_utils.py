from __future__ import annotations

"""
CARLA 工具函数
只保留本采集脚本需要的最小集合：
- carla_sync_mode: 同步模式上下文管理器
- get_ego_blueprint: 获取合适的 Ego 蓝图
"""

import contextlib
from typing import Optional
import carla


@contextlib.contextmanager
def carla_sync_mode(client: carla.Client, world: carla.World, enabled: bool, fixed_dt: float = 0.05):
    """
    同步模式上下文：
    - enabled=False 时直接 passthrough
    - enabled=True 时设置同步模式 + 固定步长
    """
    if not enabled:
        yield
        return

    original_settings = world.get_settings()
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = fixed_dt
        world.apply_settings(settings)

        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(True)
        yield
    finally:
        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)


EGO_BP_CANDIDATES = [
    "vehicle.tesla.model3",
]


def get_ego_blueprint(world: carla.World) -> carla.ActorBlueprint:
    """
    获取一个可用的 Ego 车辆蓝图，并设置 role_name / color。
    """
    lib = world.get_blueprint_library()
    for name in EGO_BP_CANDIDATES:
        try:
            bp = lib.find(name)
            if bp.has_attribute("color"):
                colors = bp.get_attribute("color").recommended_values
                bp.set_attribute("color", colors[0] if colors else "255,0,0")
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "hero")
            return bp
        except Exception:
            continue

    # 兜底：任意四轮车辆
    for bp in lib.filter("vehicle.*"):
        if bp.has_attribute("number_of_wheels") and bp.get_attribute("number_of_wheels").as_int() == 4:
            if bp.has_attribute("color"):
                bp.set_attribute("color", "255,0,0")
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "hero")
            return bp

    raise RuntimeError("未找到可用车辆蓝图。")

