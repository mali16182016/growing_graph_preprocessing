# 生长图预测数据构建

从原始归档生成五套统一的时序输入。唯一入口为 `build_dataset.py`。仅执行离线预处理，不训练模型。

## 快速开始

Python 3.12。在仓库根目录运行，默认读取同级 `../datasets/`，写入本仓库 `processed/`。原始目录只读，不需要其他仓库、历史数据快照或审计程序。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python build_dataset.py --dataset all
python build_dataset.py --verify-only
```

已有快照直接执行最后一条命令。只生成单集时指定新的输出目录，验证时使用同一组参数。

```bash
python build_dataset.py --dataset usgs_nhdplus --source ../datasets --output ../usgs_snapshot
python build_dataset.py --dataset usgs_nhdplus --output ../usgs_snapshot --verify-only
```

输入需要已解压。运行期间先写临时目录，全部指定数据集成功才发布。目标已存在即停止，不合并或覆盖。验证检查配置、文件集合与 SHA-256。默认输出及大体积本地文件不提交。自定义路径请选在工作树之外。

## 阅读顺序

1. [数据集说明](docs/Dataset_Description.md) 给出各数据源及其限制。对应配置在 configs，读取实现在 preprocessing/readers。
2. [预处理规则](docs/Preprocessing_Protocol.md) 定义首次身份、分折、标签成熟与尺度。参见 preprocessing/anchors.py 和 export.py。
3. [消费接口](docs/Data_Contract.md) 对应 processed/protocol.json。实验程序不得导入离线校验器。当前五集 D 均封禁，未签发实验二执行许可。

旧预测程序及其测试依赖旧格式，不能直接读取当前 processed。旧数据已移至同级 research_archive/20261218_preprocessing/legacy_preprocessing/processed。重放旧实验请显式指定该目录。旧测试硬编码原路径，在完成适配前不兼容。
