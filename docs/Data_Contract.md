# 数据消费接口

科研边界见预测仓库 docs/Research_Charter_v2.md。生成入口、数据路径与字段以本仓库为准。

```text
processed/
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
    optional_prior_meta/description.json
```

## 机器协议

protocol.json 的 version 为接口版本。datasets 按数据集名索引，单集记录 W、H、bounds、dev_end_idx、start、frequency、policy、role、allowed_splits_exp2、gate_exp2_dev、gate_exp3_blind_d 和 d_split_embargo。顶层 sha256 为相对目录的文件摘要，键以 / 分隔，排除清单本身。dataset_meta.json 增补 T、N、历史暴露摘要、各折人数、到达批次、早期起点、分隔配对块和单集文件摘要。

status 为 BLOCKED_PENDING_REMEDIATION，exp2_authorized=false。全局 exp2_allowed_splits 与各集 allowed_splits_exp2 仅代表范围上限。USGS 和 London 具备开发数据资格，HZMB 仅工程回放，UCI 和交通无实验二白名单。USGS 盲测为 BLOCKED_PENDING_EXPANSION，其余为 FAIL。

## 数据字段

- values 为 float64 (T,N)，缺失和未到达均为 NaN。mask 为 bool (T,N)，严格等于 isfinite(values)。timestamps 为 ISO-8601 Unicode (T,)，时间单位 D 或 h。
- ids 为按列排列的升序唯一字符串，必须保留前导零。known_before 为身份到整数槽的映射，可早于时间轴。scaler_a 的 mean 和 sd 为 A 段总体统计。
- anchors_dev.csv 仅含 A/B/C。fold 和 id 为字符串。b、t、L、n、gap、labels 分别为首值槽、起点、累计数、近期数、返回间隔和可评分步数，均为整数。is_return_slot、is_global_empty、gap_contains_global_empty 为布尔标记。display 为早期子组。禁止把 labels 或事后统计输入模型。
- optional_prior_meta 只保留说明，not_used_in_main_v2_selector=true。无物理拓扑时 has_physical_prior=false。

## 加载边界

缺字段、许可未签发或协议冲突时拒绝加载。全局和单集 d_split_embargo 均为 true。即使取得开发许可，也须先确认 dev_end_idx 等于 bounds[3]，再按只读映射截断，不得先整表读入。示意如下。

```python
dev_end = spec["bounds"][3]
if spec["dev_end_idx"] != dev_end:
    raise ValueError("Invalid development boundary")
prefix = np.load(path, mmap_mode="r", allow_pickle=False)[:dev_end].copy()
```

仅截断副本可交给工作进程。不得预激活未来节点或用 D 做拟合、筛选、确定阈值。全量散列只用于离线发布核验。

## SHA-256

`processed/protocol.json` (2026-12-18, --dataset all, Python 3.12)

`f97affa5c0b299e2752024555b492ae058b25a33bfed28325b588590a4b1ac02`
