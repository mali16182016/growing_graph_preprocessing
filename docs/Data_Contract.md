# 数据消费接口

科研边界见 `growing_graph_forecasting` 仓库《生长图多步预测研究纲领 v2》。生成入口、数据路径与字段以本仓库为准。

```text
<DATA_ROOT>/
  protocol.json
  <dataset>/
    values.npy
    mask.npy
    timestamps.npy
    ids.json
    known_before.json
    scaler_a.json
    anchors_dev.csv
    dataset_meta.json
    optional_prior_meta/
      description.json
      edges.npz              # 仅有图
      node_prior_attrs.json  # 仅有图
```

## 机器协议

protocol.json 的 version 为接口版本。datasets 按数据集名索引，单集记录 W、H、bounds、dev_end_idx、start、frequency、policy、role、allowed_splits_exp2、gate_exp2_dev、gate_exp3_blind_d 和 d_split_embargo。顶层 sha256 为相对目录的文件摘要，键以 / 分隔，排除清单本身。dataset_meta.json 增补 T、N、历史暴露摘要、各折人数、到达批次、早期起点、分隔配对块和单集文件摘要。

status 为 DEV_READY_D_EMBARGOED，exp2_authorized=true。全局 exp2_allowed_splits 与各集 allowed_splits_exp2 取交集，顶层为 ["A","B","C"]，全局和单集 d_split_embargo 均须为 true。USGS 和 London 具备开发数据资格，HZMB 仅工程回放，UCI 和交通无实验二白名单。USGS 盲测为 BLOCKED_PENDING_EXPANSION，其余为 FAIL。

## 数据字段

- values 为 float64 (T,N)，缺失和未到达均为 NaN。mask 为 bool (T,N)，严格等于 isfinite(values)。timestamps 为 ISO-8601 Unicode (T,)，时间单位 D 或 h。
- ids 为按列排列的升序唯一字符串，必须保留前导零。known_before 为身份到整数槽的映射，可早于时间轴。scaler_a 的 mean 和 sd 为 A 段总体统计。
- anchors_dev.csv 仅含 A/B/C。fold 和 id 为字符串。b、t、L、n、gap、labels 分别为首值槽、起点、累计数、近期数、返回间隔和可评分步数，均为整数。is_return_slot、is_global_empty、gap_contains_global_empty 为布尔标记。`display` 仅有两个互斥值。`"early_return"` 表示当前槽有效、此前已有有效值且中间至少隔一个缺测槽（`gap > 0`）。其余早期起点均为 `"early_other"`，包括首次有效、连续有效和当前缺测。禁止把 labels 或事后统计输入模型。

## 可选图契约

顶层 optional_prior_schema 的 version=1，path 为单集下的 optional_prior_meta/，not_used_in_main_v2_selector=true。详见[先验设计](Prior_Graph_Design.md)。各集 description.json 字段如下。

|字段|类型与检查|
|---|---|
|description、prior_kind|兼容旧说明（字符串或 null）及类型字符串 multi_channel_structural、directed_hydrological_network、geographic_distance 或 none|
|has_physical_prior、not_used_in_main_v2_selector|布尔值，后者固定 true。前者为 false 时仅有说明文件|
|directed、channels|布尔值或无图时 null，通道名字符串列表，无图为 []|
|node_count、ids_sha256|整数 N、单集 ids.json 原始字节的 SHA-256 小写十六进制字符串|
|mapped_node_count、unmapped_node_count、isolated_node_count|整数，前两者之和为 N，第三者按无入出边计，允许已映射孤点|
|edge_counts|对象，total 为 COO 记录数 E，by_channel 按通道名记录整数条数，和为 E|
|construction_principles|对象，files、rule、weight、parameters 分别为输入列表、规则、权重说明或 null、参数对象，另含领域尺度或截止日期|
|online_induced_subgraph_rule|字符串，要求用截至 t 的历史有效掩码在两端取交集|

edges.npz 仅允许 allow_pickle=False 加载。edge_index 是 int64 (2,E)，第 0 行源 u、第 1 行目标 v，均在 [0,N)。edge_weight 是 float64 (E,)，有限非负，二值边为 1。edge_channel 是 int64 (E,)，值在 [0,C)，索引 Unicode (C,) 的 channel_names，顺序须与 channels 一致。按 (edge_channel,u,v) 字典序升序。对称边已双存，不重复补反向。

node_prior_attrs.json 是长度 N 的数组，每条含 id 字符串和 mapped 布尔值。按列核对 id。HZMB 另有 element、segment、foundation_regime、alignment、estimated_chainage_m。河站另有 huc4、latitude、longitude、nhdplus_id、snap_status、snap_distance_m、reach_offset_km。交通有 lat、lon、snapshot、year。未定位字段可缺省或为空，不补零、不删列。

## 受控消费示例

仅在离线发布阶段运行完整核验。实验二先检查授权，按只读映射截断，再把截至 t 的历史副本交给模型。下面示例供外部图基线复用。主选择器只取 history 返回的历史，不调用 graph_at。t 是包含当前观测的最后一槽，未来 H 步标签另交评分器。

```python
import hashlib
import json
from pathlib import Path
import numpy as np

def history(data_root: Path, name, fold, t):
    p = json.loads((data_root / "protocol.json").read_bytes())
    spec = p["datasets"][name]
    end = spec["bounds"][3]
    if not (p["version"] == 2 and p["status"] == "DEV_READY_D_EMBARGOED"
            and p["exp2_authorized"] is True and p["d_split_embargo"] is True
            and spec["d_split_embargo"] is True and spec["dev_end_idx"] == end
            and fold in ("A", "B", "C") and fold in p["exp2_allowed_splits"]
            and fold in spec["allowed_splits_exp2"]
            and spec["gate_exp2_dev"] in ("PASS_DEV_ONLY", "DEV_ENGINEERING_ONLY")):
        raise PermissionError(name)
    k = "ABC".index(fold)
    lo, hi = spec["bounds"][k:k+2]
    if not lo <= t < t + spec["H"] < hi <= end:
        raise ValueError("invalid origin")
    folder = data_root / name
    return tuple(np.load(folder / f, mmap_mode="r", allow_pickle=False)[:end][:t+1].copy()
                 for f in ("values.npy", "mask.npy"))

def graph_at(folder, prefix_mask):
    prior = folder / "optional_prior_meta"
    d = json.loads((prior / "description.json").read_bytes())
    if (d["not_used_in_main_v2_selector"] is not True
            or d["node_count"] != prefix_mask.shape[1]
            or hashlib.sha256((folder / "ids.json").read_bytes()).hexdigest() != d["ids_sha256"]):
        raise ValueError("prior mismatch")
    seen = prefix_mask.any(axis=0)
    nodes = np.flatnonzero(seen)
    if not d["has_physical_prior"]:
        return nodes, None
    with np.load(prior / "edges.npz", allow_pickle=False) as g:
        u, v = g["edge_index"]
        keep = seen[u] & seen[v]
        local = np.searchsorted(nodes, np.stack((u[keep], v[keep])))
        return nodes, (local, g["edge_weight"][keep], g["edge_channel"][keep])
```

调用方以 `data_root: Path` 传入 `<DATA_ROOT>`。从 anchors_dev.csv 取已授权的 fold 和 t，按字符串读取 id。用 history(data_root, name, fold, t) 得到 x、m。图基线调用 graph_at(data_root / name, m)，只向模型传 x[:, nodes]、m[:, nodes] 与局部图，节点属性同样按 nodes 截取。取最近 W 槽之前先计算全历史可见性。禁止用完整图预计算度、缓存嵌入或做消息传递。片段演示单点，连续回放可递增维护 seen。

USGS 为主开发候选，London 为辅助，HZMB 只可做工程回放。开发许可不含实验三。须另建新流域快照并独立通过盲测门禁，不能重开现有 D。实验四的外部图比较不能借此授权读取 D 或开白名单外数据。

## SHA-256

`<DATA_ROOT>/protocol.json`（2026-12-18，五集全量，Python 3.12）

`8f18da4ba896ffbfd4f3e29afde7c783bbd5aac140f84cf1a632a7819ed82885`
