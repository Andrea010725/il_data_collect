# IL 数据采集独立仓库

这个仓库只负责 **CARLA 场景数据采集**，用于模仿学习（IL）的训练集构建。
采集内容与主工程保持一致，包含 4 个场景（Cones / Jaywalker / Trimma / Construction），
并输出 `vector_map(124)` 与 `未来N步轨迹(2N)`。

## 目录结构
- `collect_il_data.py` 采集入口脚本
- `collector/il/vector_map.py` 124维特征构造
- `collector/scenarios/` 四个场景及其依赖
- `collector/utils/carla_utils.py` CARLA 工具函数

## 依赖与环境
1. 需要本机已安装 CARLA，并能连接到 `host:port`（默认 127.0.0.1:2000）
2. 需要 CARLA PythonAPI（`.egg`）加入 `PYTHONPATH`
3. Python 依赖：`numpy`

示例（Linux）：
```bash
export PYTHONPATH=$PYTHONPATH:/path/to/CARLA/PythonAPI/carla/dist/carla-0.9.xx-py3.7-linux-x86_64.egg
```

## 运行方式
在仓库根目录执行：
```bash
python collect_il_data.py \
  --scenario all \
  --episodes 3 \
  --max-steps 600 \
  --future-steps 12 \
  --out il_data
```

参数说明：
1. `--scenario` 可选 `cones | jaywalker | trimma | construction | all`
2. `--episodes` 每个场景采样回合数
3. `--max-steps` 每回合最大步数
4. `--future-steps` 未来轨迹步数 N（固定为 12）
5. `--out` 输出目录

## 输出数据说明（尽可能完整）
每个场景都会生成一个 `.npz` 文件，包含：

1. `vector_map`  
   - 形状：`[M, 124]`
   - 含义：每条样本的一维特征向量
   - 结构（固定顺序）：
     - **动态物体区**（4 × 9 = 36）  
       每个物体向量：
       - 位置 (x, y) 自车坐标系
       - 尺寸 (length, width)
       - 速度 (vx, vy) 自车坐标系
       - 偏航角 yaw（相对自车，弧度制）
       - 类别ID（0.5=车辆, 1.0=行人）
       - 有效位（1.0 有效，0.0 填充）
     - **静态地图区**（4 × 22 = 88）  
       每个地图元素：
       - 10 个 2D 点坐标（拍平 = 20 维）
       - 类别ID（0.5=车道线, 1.0=边界）
       - 有效位（1.0 有效，0.0 填充）

2. `trajectory`  
   - 形状：`[M, 2N]`，N=12
   - 含义：自车未来 12 帧的轨迹点（自车坐标系）
   - 顺序：`[x1, y1, x2, y2, ... , x12, y12]`

其中 `M` 是有效样本数量（剔除了车辆停滞或碰撞后的帧）。

## 交通流可选说明
场景中若检测到 `custom_eval.TrafficFlowSpawner` 存在，会生成额外交通流；
如果本地没有该模块，脚本会自动跳过，不影响数据采集。

