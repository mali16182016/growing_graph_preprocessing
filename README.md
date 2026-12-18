# 生长图多步预测基准

当新节点只有少量历史时，旧节点的历史能否改善未来 H 步预测？基准保留到达、缺测和返回过程，用同一时刻的可见信息比较有图与无图预测。实验二已开放白名单 A/B/C，五集 D 与实验三严格封禁。

从原始归档生成五套统一的时序输入。唯一入口为 `build_dataset.py`。仅执行离线预处理，不训练模型。

## 快速开始

Python 3.12。在仓库根目录运行，默认读取同级 `../datasets/`，写入本仓库 `processed/`。原始目录只读，不需要其他仓库、历史数据快照或审计程序。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python build_dataset.py --dataset all --strict
python build_dataset.py --verify-only
```

已有快照直接执行最后一条命令。只生成单集时指定新的输出目录，验证时使用同一组参数。

```bash
python build_dataset.py --dataset usgs_nhdplus --source ../datasets --output ../usgs_snapshot
python build_dataset.py --dataset usgs_nhdplus --output ../usgs_snapshot --verify-only
```

输入需要已解压。运行期间先写临时目录，全部指定数据集成功才发布。目标已存在即停止，不合并或覆盖。验证检查配置、文件集合与 SHA-256。默认输出及大体积本地文件不提交。自定义路径请选在工作树之外。

## 原始输入检查

每次新建快照前，程序自动检查所选数据集的相对路径集合、数量和文件字节数。缺失、改名、新增匹配文件或大小变化时，程序在创建输出目录前停止。普通检查不读取观测内容，不能识别同大小替换。

```bash
# 单独检查，不生成快照
python build_dataset.py --check-inputs
# 首次部署、原始数据变更或论文复现时，逐文件核对 SHA-256
python build_dataset.py --check-inputs --strict
# 只核验一个数据集
python build_dataset.py --dataset london_smart_meters --check-inputs --strict
```

生成命令也可加 `--strict`。严格模式会额外通读所选原始文件一次。`--verify-only` 同时核验已发布产物和原始输入摘要，需要原始目录在场，不能与输入检查选项合用。

[原始输入清单](configs/raw_manifest.json) 仅记录数据集内相对路径、字节数和 SHA-256，覆盖 London 168、USGS 779（含两套 FileGDB 的 734 个组成文件）、EvoXXLTraffic 7（含坐标）、HZMB 1、UCI 1 个文件。共 956 个文件。FileGDB 按完整数据库校验，其余按读取文件校验，忽略未使用的压缩包和说明文档。运行时无需访问历史归档。

若检查失败，先核实原始数据版本和解压目录。确需更换数据源时，独立复核变更文件、读取范围和协议，重新计算受影响条目的大小与摘要，审阅清单差异后再发布新快照。程序不会自动接受变更或重写清单。

## 阅读顺序

本仓库 `docs/` 采用“思路与接口契约优先、去代码路径化”规范，具体脚本入口、目录结构与命令映射统一以本 `README.md` 为唯一维护点。

1. [数据集说明](docs/Dataset_Description.md) 给出各数据源及其限制。对应配置在 configs，读取实现在 preprocessing/readers。
2. [先验图设计](docs/Prior_Graph_Design.md) 解释结构、流路、距离与无图对照，以及在线诱导子图。
3. [预处理规则](docs/Preprocessing_Protocol.md) 定义首次身份、分折、标签成熟与尺度。
4. [消费接口](docs/Data_Contract.md) 给出授权检查、只读截断和图加载。实验进程不得运行离线全档校验。

预测仓旧加载器仍依赖 dataset_summary.json 等旧格式文件，不能直接消费本快照。数据授权不代表该加载器已适配。
