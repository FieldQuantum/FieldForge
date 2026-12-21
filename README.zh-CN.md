# FieldForge

[English](README.md) · **简体中文** · [论文](https://arxiv.org/abs/2612.26436) · [Hugging Face](https://huggingface.co/FieldQuantum/FieldForge)

FieldForge 是一个基于 Rectified Flow（整流流）的 Transformer 模型，用于从头生成晶体（DNG）和预测晶体结构（CSP）。训练、评测和采样共用 `fieldforge` 命令行入口和同一套配置驱动的流程。在配置中设置 `csp: true` 即可启用 CSP 模式。

**代码贡献**

- **Jiahao Pi** 开发了 FieldForge 的原始代码。
- **Yijun Li** 贡献了 GRPO 训练代码和复现脚本。
- **Caiyuan Ye** 整理了公开版本并验证了推理权重。

这份**复现指南**从环境搭建讲到模型训练和评测。第一次使用时，建议先按「快速上手」跑通流程。比较结果前，请仔细阅读「指标定义与关键约定」，确认评测口径一致。主流程的评测协议由 `configs/eval/*.yaml` 指定。仓库不附带预先生成的 `metrics.json`，请以实际运行得到的指标为准。论文中强化学习（GRPO 后训练）的配置、脚本和评测协议见文末「复现论文中的强化学习实验」。

代码结构、模块职责和开发约定见[开发指南](docs/DEVELOPMENT.md)。

---

## 目录

- [环境配置](#环境配置)
- [数据准备](#数据准备)
- [快速上手](#快速上手)
- [1. 训练](#1-训练)
- [2. 评测](#2-评测)
- [3. 热力学稳定性评测后端](#3-热力学稳定性评测后端)
- [4. 指标定义与关键约定](#4-指标定义与关键约定)
- [5. 输出目录结构](#5-输出目录结构)
- [测试](#测试)
- [复现论文中的强化学习实验](#复现论文中的强化学习实验)
- [引用](#引用)

---

## 环境配置

使用 `uv` 管理 Python 3.12 环境。`pyproject.toml` 指定了 PyTorch 2.8 和 CUDA 12.8。

```bash
git clone https://github.com/FieldQuantum/FieldForge.git
cd FieldForge
uv python install 3.12
uv sync --frozen
source .venv/bin/activate
```

安装后，`pyproject.toml` 的 `[project.scripts]` 会将命令行入口安装到 `.venv/bin/fieldforge`。下文命令可以在激活虚拟环境后直接运行 `fieldforge ...`，也可以用 `uv run fieldforge ...`。

## 数据准备

数据存放在 `data/<dataset_name>/` 下。

```bash
fieldforge download --datasets all          # 也可从 mp20 / alex_mp20 / mpts_52 中任选
```

`--datasets` 默认为 `all`。**下载程序直接从原始来源获取数据，本项目不提供镜像，也不重新分发数据。** 下载逻辑见 `src/fieldforge/core/datasets/download.py`，版权信息见 `NOTICE`。

| 数据集 | 来源 | 处理方式 |
| --- | --- | --- |
| `mp20` | [chaitjo/MP20_ADiT](https://huggingface.co/datasets/chaitjo/MP20_ADiT) | 获取 `raw/all.csv` 后，由 `split_mp20.py` 在本地划分为训练集、验证集和测试集，分别有 27,138、9,046 和 9,045 条，逐行与标准划分一致 |
| `mpts_52` | [DiffCSP](https://github.com/jiaor17/DiffCSP/tree/main/data/mpts_52) | 直接使用已划分好的三个 CSV 文件 |
| `alex_mp20` | [OMatG/Alex-MP-20](https://huggingface.co/datasets/OMatG/Alex-MP-20) | 原始格式为 Parquet。使用 pymatgen 在本地根据 `cell`、`positions` 和 `atomic_numbers` 重建 `cif` 列，约需 8 分钟，每秒约 1,500 个结构。仓库自带的主训练配置未使用该数据集 |

数据集类 `MP20Tokens` 定义在 `src/fieldforge/core/datasets/mp20_tokens.py` 中。每个样本是一个字典，包含 `A0`（原子类型，用 0 填充）、`F1`（分数坐标）、`Y1`（六维晶格表示）、`pad_mask` 和 `num_atoms` 等字段。`--nmax` 限定每个晶胞的最大原子数，默认值取决于 `dataset_name`。`mp20` 和 `alex_mp20` 为 20，`mpts_52` 为 52。

## 快速上手

完成环境配置后，可以先用一个预训练模型生成两个晶体。请将可信的 `FieldForge-MP20-PT.pt` 放在仓库根目录。

```bash
fieldforge sample -c configs/eval/dng.yaml --ckpt FieldForge-MP20-PT.pt \
  --set sample_mode=regular --set num_samples=2 --set save_cifs=true \
  --set device=cpu --set output_dir=outputs/sample/quickstart
```

生成的 CIF 文件保存在 `outputs/sample/quickstart/cifs/`。此示例在 CPU 上运行，无需训练模型、准备相图或编译 NequIP。每个子命令都支持 `--help`，运行 `fieldforge --help` 查看全部六个子命令。

采样时出现忽略评测专用参数的警告是正常的。`sample` 从检查点读取 RF 步数，不使用评测配置里的 `rf_aa_coords`。要运行 AA4 评测，请使用 `fieldforge eval`。

使用 `eval` 或 `sample` 时，可以用 `--ckpt PATH` 指定可信的本地检查点，也可以用 `--model PATH_IN_REPO` 指定 [FieldQuantum/FieldForge](https://huggingface.co/FieldQuantum/FieldForge) 中可信的 `.pt` 文件。请使用仓库文件列表中显示的相对路径，并确保有读取权限。下载的文件会缓存在本地。两个选项同时出现时，`--ckpt` 优先。

以下六个 DNG 检查点均使用 `--set sample_mode=regular`。

| 模型别名 | Hugging Face 文件 |
| --- | --- |
| `ff-dng-mp20` | `FieldForge-MP20-PT.pt` |
| `ff-dng-mp20-sft` | `FieldForge-MP20-PT-SFT.pt` |
| `ff-dng-mp20-sft-rl` | `FieldForge-MP20-PT-SFT-RL.pt` |
| `ff-dng-alex-mp20` | `FieldForge-AlexMP20-PT.pt` |
| `ff-dng-alex-mp20-sft` | `FieldForge-AlexMP20-PT-SFT.pt` |
| `ff-dng-alex-mp20-sft-rl` | `FieldForge-AlexMP20-PT-SFT-RL.pt` |

这六份文件只包含推理权重。需要独立 EMA 状态的 RL 训练脚本应使用原始训练检查点。

公开的 Alex-MP-20 RL 检查点与论文评测使用的版本不同。

## 1. 训练

先下载对应的数据集，再选择一条训练命令。DNG 和 MPTS-52 CSP 默认使用两张 GPU，MP-20 CSP 默认使用四张 GPU。若不使用 Weights & Biases，可追加 `--set no_wandb=true`。

```bash
fieldforge train -c configs/train/dng.yaml
fieldforge train -c configs/train/csp_mp20.yaml
fieldforge train -c configs/train/csp_mpts.yaml
```

DNG 和 CSP 的主配置都通过 `_base_: ../base.yaml` 继承基础配置。两者共用的参数集中在 `configs/base.yaml` 中，包括 GEM、坐标 3D-RoPE、RF 目标函数、训练路径噪声、EMA 和 sandwich-norm 等。各任务在 `configs/train/{dng,csp_mp20,csp_mpts}.yaml` 中覆盖 `type_encoding`、`d_model`、`batch_size`、`best_ckpt_selector` 等不同参数。用 `fieldforge resolve` 可展开各配置，查看最终的扁平化 JSON，无需启动训练。

```bash
fieldforge resolve -c configs/train/dng.yaml
```

**自动续训**由顶层字段 `resume` 控制。主配置将这项选择留到运行时。

- 省略或设为 `auto` 时，程序在 `<output_dir>/checkpoints/` 下查找步数最大的 `step_*.pt`，找到后继续训练，否则从头开始。
- 设为 `none` 时，禁用自动续训。
- 其他字符串按指定的检查点路径处理。

```bash
fieldforge train -c configs/train/dng.yaml                    # 有检查点则续训，否则从头开始
fieldforge train -c configs/train/dng.yaml --set resume=none  # 强制从头训练
```

**用 `--set key=value` 覆盖配置**时，程序会按 YAML 语法解析值并保留类型。**已有分组的参数必须写完整的点分路径**，例如 `--set sampling.sample_frequency=999`。分组仅用于组织配置，展开时组名不会成为命令行参数名的一部分。直接写 `--set sample_frequency=999` 会新增同名顶层键，展开时程序检测到重名就会退出。

```
ValueError: config key 'sample_frequency' appears in two places (sampling and <top level>);
group names are not part of the flag name, so same-named keys across groups would overwrite each other -- rename or merge them
```

**多 GPU 训练**时，若 `launcher.nproc_per_node > 1`，`fieldforge train` 会自动通过 `torchrun --nproc_per_node=<N> --master_port=<configured, or derived from run_name>` 重新启动。主端口可直接配置，也可由 `run_name` 推导。`configs/train/{dng,csp_mp20,csp_mpts}.yaml` 均已包含 `launcher:` 配置，无需手动拼接命令。

### 复现双卡训练

预训练使用 `configs/train/dng.yaml`，微调使用 `configs/train/sft_dng.yaml`。两者均启动两个进程，每张 GPU 每批处理 64 个结构，全局批量为 128。SFT 从 DNG 第 1,500,000 步的检查点开始。

| 训练任务 | 峰值学习率 | 预热步数 | 总步数 | 验证间隔（步） | 检查点间隔（步） |
|---|---:|---:|---:|---:|---:|
| DNG | 2e-4 | 2,000 | 2,500,000 | 500 | 50,000 |
| SFT | 3e-5 | 1,000 | 50,000 | 500 | 5,000 |

测量训练初期耗时时，请保留配置中的 `max_steps`。它决定学习率调度，并限制预热步数。DDP 在启动时同步固定的几何与嵌入缓冲区。即使启用 BF16 自动混合精度，梯度也以 FP32 归约。遇到非有限值时，各进程会先一致决定是否跳过本次更新，再修改优化器、调度器或 EMA。

### 选择和保存检查点

两种 DNG 预训练配置都会先将验证损失最低的检查点保存为 `best.pt`。首次得到有限的 MSUN 分数后，只有更高的 MSUN 才会替换它。关闭热力学评测时，始终按验证损失选择。`best_meta.json` 记录选中的步数和指标。在原目录续训会恢复该记录，从头训练或从其他检查点热启动会重新建立记录。评测最后一步使用 `final.pt`，评测指定步数使用带编号的检查点。

DNG 预训练默认对 `best.pt` 和定期保存的检查点启用 `checkpoint.async_ckpt`。主进程（rank 0）先序列化训练状态，随后训练继续，文件在后台写入。标准模型约需额外 1.1 GB 主机内存。同时最多有一次写入尚未完成，下一次保存和最终保存都会等待它结束。设置 `--set checkpoint.async_ckpt=false` 可改为同步写入，两种模式下验证、采样和定期保存的间隔相同。

用 `--set 'checkpoint.extra_ckpt_steps=[2219000]'` 可以在指定的优化器步数额外保存检查点。原有周期不变，自动续训也会考虑这些文件。

从头训练时，若要沿用已有元素码表，可设置 `--set checkpoint.initial_codebook=/path/to/table.pt`。文件应由 `torch.save` 保存，仅包含一个 FP32 张量，行顺序与 `element_codebook` 一致。此选项只初始化码表。续训和热启动直接读取来源检查点中的码表。

### 可选的 CUDA 加速 DNG 训练

`configs/train/dng_fast.yaml` 继承 DNG 配置，使用 `torch.compile` 编译重复的 Transformer 块，并启用融合版 AdamW。默认双卡，每卡批量为 64。单卡训练时，将批量设为 128 可保持全局批量不变。

```bash
# 双卡
fieldforge train -c configs/train/dng_fast.yaml

# 单卡，使用独立输出目录，确保只从本次实验续训
fieldforge train -c configs/train/dng_fast.yaml \
    --set launcher.nproc_per_node=1 --set optim.batch_size=128 \
    --set output_dir=outputs/train_dng/dng_FF_fast_single
```

首次训练步包含编译开销。验证和采样使用即时执行模式。两个版本的检查点键名和元素码表格式一致。编译和融合版 AdamW 可能改变浮点舍入结果。若要使用原始优化器和即时执行模式，请选择 `dng.yaml`。续训或比较实验时，保持 GPU 数量、优化器和编译设置一致。

SFT 加速版使用 `fieldforge train -c configs/train/sft_dng_fast.yaml`，沿用 `sft_dng.yaml` 的起始检查点和数据路径，输出到独立目录。分块编译与整模型编译 `optim.compile` 互斥。

所有训练配置在 `data.num_workers` 为正数时都会跨轮次复用数据加载进程。每轮重新设置随机种子，以保持原有的打乱顺序和数据增强随机序列。设置 `--set data.num_workers=0` 可在主进程加载数据。

### 可选的 CUDA 加速 MP-20 CSP 训练

与原始训练对比时，请使用 `configs/train/csp_mp20_preserve.yaml`。它保留 MP-20 的整模型编译、原始 AdamW 更新和 FP32 梯度归约。训练时各层独立计算边特征，验证和采样时在一次前向传播内复用固定边特征。每层仍有独立的可训练投影。默认由四个 CPU 进程匹配验证结构，检查点异步写入。CPU 资源有限时可设置 `--set sampling.csp_match_workers=1`。

默认使用四张 GPU，每张卡的批量为 64。以下单卡和双卡命令均保持全局批量为 256，并使用独立目录，避免自动续训时读取其他实验的检查点。

```bash
# 单卡
fieldforge train -c configs/train/csp_mp20_preserve.yaml \
    --set launcher.nproc_per_node=1 --set optim.batch_size=256 \
    --set output_dir=outputs/train_csp/FF_csp_mp20_preserve_single

# 双卡
fieldforge train -c configs/train/csp_mp20_preserve.yaml \
    --set launcher.nproc_per_node=2 --set optim.batch_size=128 \
    --set output_dir=outputs/train_csp/FF_csp_mp20_preserve_dual
```

两种配置均训练 2,500,000 步，每 500 步验证一次，每 5,000 步采样一次，每 250,000 步保存一次带编号的检查点。请沿用各实验的 `checkpoint.extra_ckpt_steps` 设置。比较实验时，保持 GPU 数量、每卡批量和软件版本一致。

**在线采样注意事项。** 编译或 DDP 包装可能为参数名添加前缀，导致旧版在线 `sample_ema` 流程实际采样普通权重，影响 `best.pt` 的选择。EMA 从未包装的模型更新并保存。比较 EMA 时，请使用 `configs/eval/csp_mp20.yaml` 和 `sample_mode=ema`，离线评测相同步数的检查点。

单独测试速度时可使用 `configs/train/csp_mp20_fast.yaml`。它启用融合版 AdamW、训练时共享边特征和异步写入，默认串行匹配。多卡训练可用 `--set optim.ddp_bf16_compress=true` 压缩梯度桶，要求 GPU 和 NCCL 均支持 BF16。这些改动可能影响舍入和训练轨迹，请为每次运行使用独立的输出目录。

### SFT 后训练（仅加载权重的热启动）

```bash
fieldforge train -c configs/train/sft_dng.yaml
```

`configs/train/sft_dng.yaml` 用于 DNG 主流程的凸包上样本微调。它从 `dng.yaml` 训练得到的 `step_1500000.pt` 热启动，仅加载权重，在 MP-20 训练集中 `e_above_hull` 最低的 5,000 条数据上微调。学习率为 3e-5，预热 1,000 步，共训练 50,000 步，全局批量为 128，每 5,000 步保存一次。用 `configs/eval/dng.yaml` 逐个离线评测检查点，选出用于报告结果的训练步数。

修改配置时请注意两个字段。

- **`init_from`** 只从起始检查点加载模型和 EMA，优化器、学习率调度器重新初始化，步数从 0 开始。`resume` 会完整恢复训练状态，包括步数和学习率阶段。两种显式加载方式互斥，同时指定会被 `validate_args` 拒绝。`type_encoding` 决定嵌入维度，必须与起始检查点一致，否则热启动会立即报错。自动续训的优先级更高。如果 `output_dir` 已有本次 SFT 的 `step_*.pt`，程序会从中断处继续，忽略 `init_from` 并打印提示。设置 `--set resume=none` 可强制从基础模型重新热启动。
- **`metrics_data_root` 必须指向完整的 `data/mp20`**。如果新颖性、唯一性和 wdist 的参考集也缩小为 5,000 条，筛掉的约 22,000 个结构就可能被误判为新结构，导致 novel、UN 和 MSUN 偏高，无法与基础模型比较。该字段保存在检查点的 `model_args` 中，离线评测会自动继承。

`build_sft_subset` 支持 `random`、`on_hull`、`low_hull` 和 `qb` 四种筛选方式。`--dataset-root` 可将结果写入与 `data/mp20` 布局相同的训练目录（`raw/{train,val,test}.csv`）。验证集和测试集从 MP-20 原样复制，仅训练集换成筛选后的样本。

```bash
# sft_dng.yaml 使用的 lowhull 子集取 E_hull 最低的 5,000 条。MP-20 训练集有 11,959 条 E_hull=0 的记录，稳定排序后取前 5,000 条
python -m fieldforge.core.datasets.build_sft_subset --input data/mp20/raw/train.csv \
    --mode low_hull --target-size 5000 --output data/mp20_sft_lowhull/selection.csv --dataset-root data/mp20_sft_lowhull
# 相同规模的随机对照组
python -m fieldforge.core.datasets.build_sft_subset --input data/mp20/raw/train.csv \
    --mode random --target-size 5000 --seed 42 --output data/mp20_sft_random/selection.csv --dataset-root data/mp20_sft_random
```

要**逐行复现下表使用的训练子集**，请使用仓库附带的 ID 列表。不同 pandas 版本对凸包上同分样本的排序可能不同。用 `--mode low_hull` 重新选出的 5,000 条与原列表有 54 条差异，这些样本的 E_hull 均为 0。

```bash
python -m fieldforge.core.datasets.build_sft_subset --input data/mp20/raw/train.csv \
    --ids-file configs/sft/mp20_sft_lowhull_5000_ids.txt --output data/mp20_sft_lowhull/selection.csv --dataset-root data/mp20_sft_lowhull
```

下表为本地 DNG 评测结果，使用 `configs/eval/lematbench.yaml` 的交集统计方式，合并 10 个随机种子的结果。每个种子生成 1,000 个结构、弛豫 250 个。基础模型取 `dng_FF` 的第 1,500,000 步。

| 模型 | MSUN | SUN | 稳定率 | 亚稳率 | 新颖率 |
|---|---|---|---|---|---|
| 基础模型 FF@1.5M | 0.5532 | 0.1040 | 0.1440 | 0.7360 | 0.8176 |
| + lowhull 5k，SFT 20k 步 | 0.5644 | 0.1564 | 0.2208 | 0.7816 | 0.7840 |
| + 随机 5k，SFT 10k 步（对照） | 0.5496 | 0.1044 | 0.1460 | 0.7444 | 0.8024 |

`sft_dng.yaml` 关闭了 `best_ckpt`。训练时要到 `no_thermo_before_steps`（90,000 步）之后才会按 MSUN 选择检查点。SFT 总共只有 50,000 步，期间选择器会一直按完整 MP-20 上的验证损失选择，偏向与原分布差异最小的模型。这与 SFT 的目标相悖，因此不采用该流程选出的 `best.pt`。

## 2. 评测

下例使用各训练配置默认输出的 `best.pt`。如需评测其他检查点，请替换文件路径。完整 DNG 评测需要先准备第 3 节中的相图和批量弛豫用的 NequIP 模型。只需检查生成质量时可直接运行下方的快速评测。

**DNG 用 `report_dir`，CSP 用 `output_dir`。** 用错参数名时，`config_to_args` 会发出「无法识别的键」警告并跳过该项，结果仍写入默认目录。

```bash
fieldforge eval -c configs/eval/dng.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt --set report_dir=outputs/eval_dng/myrun
fieldforge eval -c configs/eval/csp_mp20.yaml --ckpt outputs/train_csp/FF_csp_mp20/checkpoints/best.pt --set output_dir=outputs/eval_csp/myrun
fieldforge eval -c configs/eval/csp_mpts.yaml --ckpt outputs/train_csp/FF_csp_mpts/checkpoints/best.pt --set output_dir=outputs/eval_csp/myrun_mpts
```

省略输出目录时，程序会根据协议参数生成 `outputs/{eval_dng,eval_csp}/<run_name>_aa<AA>_<THERMO_COUNT>`。可用 `--ckpt`、`--model` 或配置字段 `train_output_dir` 指定检查点。未提供模型来源时，评测会报错退出。

评测 YAML 文件定义本地评测协议。DNG 输出 `metrics.json`，CSP 输出 `csp_eval_<split>.json`。本地指标与论文 LeMat-GenBench 结果的区别见第 4 节。

**快速评测**会跳过耗时的 NequIP 弛豫，数分钟内给出 validity、unique、novel、UN 和 wdist。结果不包含 stable、SUN 或 MSUN。

```bash
fieldforge eval -c configs/eval/dng_fast.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt
# 等价于 configs/eval/dng.yaml --set thermo_count=0
```

**查看指标表**时，`fieldforge table` 只解析 DNG 的 `metrics.json`。CSP 的结果保存在 `<output_dir>/csp_eval_<split>.json`，可直接查看或用 `jq` 读取。

```bash
fieldforge table outputs/eval_dng/myrun                 # 递归查找子目录中的 metrics.json
fieldforge table outputs/eval_dng/myrun --format markdown
```

若用 `--index_start` 和 `--limit` 把大型 CSP 测试集分到多张 GPU 上运行，请用 `fieldforge.core.scripts.merge_csp_shards` 合并结果。`match_rate` 按测试样本数加权，`mean_rms` 按匹配成功数加权。直接取算术平均会引入偏差。

```bash
.venv/bin/python -m fieldforge.core.scripts.merge_csp_shards outputs/eval_csp/myrun/shard*
```

**生成可提交到 LeMat-Bench 的结构**时，按多个随机种子分别采样，得到弛豫后的 CIF 文件。

```bash
fieldforge eval -c configs/eval/lematbench.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt --set report_dir=outputs/eval_dng/myrun_lemat
```

`configs/eval/lematbench.yaml` 中的 `num_samples` 和 `thermo_count` 表示**总数**，默认分别为 10,000 和 2,500。`seeds` 默认包含 10 个随机种子。命令行程序将总数除以 `len(seeds)` 并向下取整，按种子逐次运行，把 `run_name` 固定为 `seed_<S>`，结果写入 `<report_dir>/seed_<S>/`。

**总数不能整除种子数时，程序仍会继续。** 标准错误输出会提示少处理了多少个样本，实际生成或弛豫的总数会低于配置值。全部运行结束后，请手动合并样本池，并按交集口径重新计算 U/N 和 MSUN/SUN。

```bash
.venv/bin/python -m fieldforge.core.scripts.aggregate_10seed_lemat --report_dir outputs/eval_dng/myrun_lemat
```

报告汇总指标前，请确认所有种子都完成了评测，每个 CIF 都可读取且与能量记录逐一对应。默认配置应有 10 个种子、2,500 个弛豫结构。若有缺失、损坏或被过滤的结构，汇总时可能出现分母变化或结构与能量错位，请先核查各个种子的结果。

**仅离线采样**时，只生成结构，跳过评测流程。

```bash
fieldforge sample -c configs/eval/dng.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt --set output_dir=outputs/sample/myrun --set num_samples=256
```

默认输出 `samples.pt`、`samples.xyz` 和 `summary.json`。`sample` 解析器会对评测配置中的每个 thermo 或 nequip 专用字段发出无法识别的键名警告，随后忽略它们，这是预期行为。

## 3. 热力学稳定性评测后端

稳定性评测根据高于凸包的能量（E above hull）计算亚稳率、稳定率和 MSUN。可选后端为 CHGNet 和 NequIP。命令行参数默认为 CHGNet，完整 DNG 评测配置指定了 NequIP。

**相图与凸包。** 两种后端都需要 Materials Project 相图文件 `2023-02-07-ppd-mp.pkl`。配置字段 `thermo_ppd_mp` 默认指向 `data/mp20/hull/2023-02-07-ppd-mp.pkl`。解压后约 2 GB，Figshare 上的 `.pkl.gz` 压缩包约 220 MB。

文件来自 [Matbench Discovery v1.0.0（Figshare）](https://figshare.com/articles/dataset/Matbench_Discovery_v1_0_0/22715158?file=40344436)。

下载后将文件放到 `data/mp20/hull/2023-02-07-ppd-mp.pkl`。若下载的是 `.pkl.gz`，可以解压，也可以将 `thermo_ppd_mp` 直接指向 `.gz` 文件。该相图由 pymatgen 处理，包含对 `MaterialsProject2020Compatibility` 修正类的引用。默认的 `--thermo_ehull_method mp2020_like` 协议也源于此。

**相图文件需单独下载。** `fieldforge download --datasets all` 只下载 `mp20`、`alex_mp20` 和 `mpts_52` 三个晶体结构数据集（见 `datasets/download.py::VALID_DATASETS`）。相图文件适用 Matbench Discovery 的许可和引用要求，请通过上面的 Figshare 链接获取。

没有相图文件时仍可快速评测。运行 `fieldforge eval -c configs/eval/dng_fast.yaml` 并指定模型来源，或在评测配置上追加 `--set thermo_count=0`。程序将跳过 NequIP 或 CHGNet 弛豫，在数分钟内计算 validity、unique、novel、UN 和 wdist，无法计算 `thermo_stable_rate`、SUN 和 MSUN。

以下示例需要 CUDA。请选择需要的编译目标。

**NequIP** 使用 mir-group 发布的 [NequIP-OAM-L v0.1](https://www.nequip.net/models/mir-group/NequIP-OAM-L:0.1)（见 NOTICE）。`mir-group/NequIP-OAM-L:0.1` 是模型库中的标识，`nequip-compile` 会自动下载权重。

使用前需要将模型编译成 `.nequip.pt2`。`nequip_compile_path` 可指向单个文件、目录或通配路径，默认为 `data/mlip/nequip/*.nequip.pt2`。编译目标 `--target` 必须与 `nequip_relax_mode` 匹配。

```bash
mkdir -p data/mlip/nequip
# 批量弛豫（主评测流程使用 --nequip_relax_mode batch）
nequip-compile mir-group/NequIP-OAM-L:0.1 \
  data/mlip/nequip/NequIP-OAM-L-batch.nequip.pt2 \
  --mode aotinductor --device cuda --target batch

# 逐个弛豫（--nequip_relax_mode sequential）
nequip-compile mir-group/NequIP-OAM-L:0.1 \
  data/mlip/nequip/NequIP-OAM-L-ase.nequip.pt2 \
  --mode aotinductor --device cuda --target ase
```

`--target ase` 对应 `nequip_relax_mode: sequential`，`--target batch` 对应 `nequip_relax_mode: batch`。两者混用会在启动时报错。

## 4. 指标定义与关键约定

**本地 DNG 与 LeMat-GenBench 对 MSUN 的定义不同。** 本地 DNG 将高于凸包的能量不超过 0 eV/atom 的结构计为稳定，并将不超过 0.1 eV/atom 的结构全部计入亚稳集合。因此本地 MSUN 已包含 SUN，两者相加会重复计算稳定结构。论文的 LeMat-GenBench 评测将稳定和亚稳结构分开统计。比较结果前，请先确认所用协议。

1. **SUN 和 MSUN 在弛豫池内按交集计算。** 弛豫池取前 `thermo_count` 个可构建的结构。`eval/thermo_{stable,metastable}_rate` 是该池内的稳定率和亚稳率。弛豫后需要重新计算唯一性（U）和新颖性（N），即在池内去重，再与训练集比对。SUN 的分子是同时满足稳定、唯一和新颖的结构数，MSUN 使用对应的亚稳判据。两者均除以送入弛豫的结构总数，弛豫失败的结构按不稳定计，仍计入分母。可在 `metrics.json` 中确认 `meta.sun_definition == "relaxed_pool_intersection"`。顶层的 `unique`、`novel` 和 `un_rate` 针对生成阶段的整个批次，请与弛豫池内的指标分开使用。

2. **旧版边际比率乘积法已移除。** 过去用 `metastable_rate × un_rate` 估算 MSUN，并写入评测结果的 `marginal_product/*` 和十种子汇总结果的 `pool_MSUN_DEPRECATED_product`。两个因子分别来自包含 `thermo_count` 个结构的弛豫池和包含 `num_samples` 个结构的生成池。乘法还假设稳定性与「唯一且新颖」相互独立。实测两者负相关，越稳定的结构越可能已存在于 MP 中，新颖性也越低。旧方法会使 MSUN 偏高约 0.05、SUN 偏高约 0.02。含这些旧字段的结果不能直接与第 1 条的结果比较。

3. **弛豫池的选取规则固定。** 当前仅支持选取前 `thermo_count` 个可构建结构，与旧评测脚本中的 `THERMO_POOL=all` 一致。旧版 `un` 模式会先按唯一性和新颖性筛选，再做弛豫，现已停用。比较 `old_eval/` 下的历史结果或旧乘积法结果时，务必检查 `meta.sun_definition`。定义不同，数值变化就不能直接归因于模型性能。

4. **核对元素编码和码表。** DNG 使用 `subatomic_tokenizer_pca_16`，CSP 使用 `atomic_number`。配置见 `configs/train/{dng,csp_mp20,csp_mpts}.yaml`。诊断或复用检查点前，先读取顶层字段 `ckpt['type_encoding']`，避免误用 `--type_encoding` 的 argparse 默认值 `atomic_number`。PCA 模型按余弦相似度选择最近的元素向量。若套用独热编码的 argmax 解码，预测会集中到轻元素，造成 `comp_valid` 异常偏低。更换编码必须从头训练。

   新的预训练、SFT 和 GRPO 检查点都将完整的 FP32 元素向量保存在 `ckpt["element_codebook"]` 中。原子序数 `Z` 对应第 `Z - 1` 行，DNG 码表形状为 `(94, 16)`。填充值始终为零，学习得到的 MiAd 向量保存在模型权重中。续训、热启动、评测和采样直接使用保存的码表，无需重新拟合 PCA。导出权重时请同时保留该字段、`type_encoding` 和 `type_dim`。

   加载器也识别旧字段 `type_encoding_table`。若两个字段都缺失，程序会发出警告并在本地重建码表。不同环境可能产生不同的 PCA 向量，单凭模型权重无法恢复原码表。对于可信的旧检查点，可在原训练环境中运行一次以下代码，保存可移植的副本。

   ```python
   import torch
   from fieldforge.core.common.checkpoint import type_encoding_fields, type_encoding_from_ckpt

   ckpt = torch.load("final.pt", map_location="cpu", weights_only=False)
   ckpt.update(type_encoding_fields(type_encoding_from_ckpt(ckpt)))
   torch.save(ckpt, "final_with_codebook.pt")
   ```

5. **路径噪声只在训练时注入。** `configs/base.yaml` 中的 `rf_train_noise_*` 控制训练时的路径噪声。`configs/eval/*.yaml` 将 `rf_stochastic_eta_{type,frac,lat}` 设为 `0.0`，采用确定性采样。生成时额外加入噪声会使几何结构模糊并降低有效率，请保持关闭。

6. **DNG 评测默认开启坐标反退火，CSP 默认关闭。** `configs/eval/` 下的 `dng.yaml`、`dng_fast.yaml` 和 `lematbench.yaml` 均设置 `rf_aa_coords: 4`。这是报告结果时采用的设置，采样时按 `scale(t)=1+aa·t` 放大分数坐标的漂移量。

   两次独立训练的 13 个检查点呈现一致趋势。MSUN 增加 0.05，稳定率增加 0.016，有效率增加 0.024，凸包上方能量降低 0.026。与此同时，新颖率降低 0.054，唯一且新颖的比例降低 0.060，wdist 也变差，元素频率距离从 0.64 增至 1.12，密度距离从 0.115 增至 0.228。

   关闭反退火做对照时，追加 `--set rf_aa_coords=0`，同时修改 `run_name`，以免覆盖已有输出。**报告 SUN/MSUN 和 wdist 时，两张表必须使用相同的 aa 值。** `configs/eval/csp_{mp20,mpts}.yaml` 保留 aa=0。CSP 的最优值随配置变化，可能为 4、6、8 或 12，需要针对各检查点重新搜索。

7. **提交 LeMat-Bench 的结构应从整个生成批次随机抽取。** 预先只保留唯一且新颖的结构会引入偏差。`configs/eval/lematbench.yaml` 对应的命令不会预先做 UN 筛选，自编提交脚本也应遵循这一约定。

8. **检查热力学后端依赖。** 两种后端都需要 MP 相图文件 `2023-02-07-ppd-mp.pkl`。NequIP 还需要预编译的 `.nequip.pt2` 文件。`--target ase` 配合 `nequip_relax_mode: sequential`，`--target batch` 配合 `nequip_relax_mode: batch`，详见上一节。

9. **用 `--set` 覆盖分组参数时写完整路径。** 例如 `--set sampling.sample_frequency=999`。只写键名会造成顶层键与组内键重名，展开配置时程序就会报错退出。完整错误信息见[训练](#1-训练)。

10. **多种子配置中的样本数为总数。** `configs/eval/lematbench.yaml` 中的 `num_samples` 和 `thermo_count` 会分别除以 `len(seeds)`，向下取整后分配给每个种子。不能整除时，程序会向标准错误输出写入警告并继续运行，实际总数会少于配置值。

## 5. 输出目录结构

**训练**使用 `--output_dir`，`configs/train/{dng,csp_mp20,csp_mpts}.yaml` 中均已配置。

```
outputs/train_dng/dng_FF/                  （或 outputs/train_csp/FF_csp_mp20/ , FF_csp_mpts/）
├── checkpoints/
│   ├── best.pt              # 启用 best_ckpt 时选出的最佳检查点
│   ├── final.pt
│   ├── step_<N>.pt          # 每隔 ckpt_every 步保存一次
│   └── step_latest.pt / epoch_latest.pt
├── samples/<tag>_step_<step>/...
└── train.log
```

**DNG 评测**使用 `--set report_dir=...`，默认路径为 `outputs/eval_dng/<run_name>_aa<AA>_<THERMO_COUNT>`。

```
<report_dir>/
└── <run_name>/                # 默认 eval_<timestamp>，可用 --set run_name=... 指定
    ├── metrics.json           # fieldforge table 读取此文件，其中包含 meta.sun_definition
    ├── samples.pt             # 启用 save_samples_pt 时保存
    └── relaxed_samples/*.cif  # 启用 save_all_relaxed 时保存
```

**CSP 评测**使用 `--set output_dir=...`，结果写入 `<output_dir>/csp_eval_<split>.json`。

**LeMat-Bench** 将各随机种子的结果保存在 `<report_dir>/seed_<S>/...`。汇总后，`<report_dir>/lemat_pool/` 存放合并后可提交的 CIF 文件，`<report_dir>/aggregate.json` 保存汇总指标。

## 测试

`tests/test_reproduction.py` 会逐一运行本指南中的复现流程，包括构建 SFT 子集、预训练（`dng.yaml`）、SFT 热启动（`sft_dng.yaml`）、CSP（`csp_mp20.yaml`）、`fieldforge eval`、`fieldforge sample` 和两轮 GRPO 强化学习。测试在 CPU 上使用 24 个合成的 MP-20 结构和一个几十 KB 的小模型。耗时取决于依赖加载和存储速度。配置好环境后建议先运行测试，确认命令入口、配置和检查点格式在本机可用。

```bash
uv run --extra rl --group dev pytest tests/ -q
```

若虚拟环境只读，且导入 AMD 时报 Numba 缓存错误，可先运行 `export NUMBA_CACHE_DIR="$(mktemp -d)"` 再重试。

复现测试中的 RL 流程使用模拟实现替代 NequIP 和 AMD，无需安装 `--extra rl`。要验证真实的奖励计算流程，请按 [MP-20 复现指南](scripts/rl/mp20/README.md) 运行 `PREPARE_ONLY=1` 预检。

`ruff.toml` 定义了完整规则集 `select = ["E", "F", "I", "UP", "B"]`。持续集成配置 `.github/workflows/ci.yml` 当前只强制执行 F 类规则（Pyflakes），检查未使用的导入或变量、未定义的名称等问题。

```bash
ruff check --select F src/ tests/
```

在本地复现相同检查可运行以下命令。

```bash
uv run ruff check --select F src/ tests/
```

如需同时检查代码风格，运行 `ruff check src/ tests/`。

## 复现论文中的强化学习实验

强化学习（GRPO 后训练）已集成到 `fieldforge` 包中。RL 模块只实现 GRPO 训练逻辑，直接复用核心模块中的模型、流、数据处理和热力学代码。

- [GRPO 实现](src/fieldforge/rl) 的命令行入口为 `fieldforge-rl-train`。
- [方法和论文配置](configs/rl) 包含实验配置，[strict-625 配置](configs/eval/strict625.yaml) 定义本地评测协议。
- [启动和严格评测脚本](scripts/rl) 用于运行实验。
- [方法和评测说明](docs/rl) 介绍相关细节。

RL 检查点的采样和评测使用 `fieldforge sample` 和 `fieldforge eval`。各迭代检查点没有独立的 EMA 权重，请传入 `--set sample_mode=regular`。strict-625 评测流程从 `fieldforge eval` 的输出中取出恰好 625 个弛豫后的结构，交给 LeMat-GenBench（MACE）评分。

安装 RL 额外依赖后，按 [MP-20 复现指南](scripts/rl/mp20/README.md) 指定检查点、数据、原子间势和评测缓存路径。随后可从仓库根目录启动论文正文中的 MP-20 实验。

```bash
uv sync --extra rl --group dev
BATCH_TAG=paper_repro_r1 GPU_LIST=0,1,2,3 \
  bash scripts/rl/mp20/reproduce.sh
```

如需从新的 SFT 检查点开始，请参阅[单卡 FP32 GRPO 训练](scripts/rl/mp20/README.md#single-gpu-fp32-training-with-a-new-sft-checkpoint)。加速脚本复用策略网络输出，编译 Transformer 块并使用融合版 AdamW。

大型基础模型和 RL 检查点、数据集及原子间势均未纳入 Git，启动脚本通过 SHA-256 校验文件。仓库也未附带论文的结构证据包（10 个随机种子，每个种子 250 个弛豫后的 CIF 文件）。

## 引用

如果使用 FieldForge，请引用[我们的论文](https://arxiv.org/abs/2612.26436)。

```bibtex
@misc{pi2026fieldforge,
  title = {{FieldForge}: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation},
  author = {Jiahao Pi and Yijun Li and Shiqian Tan and Caiyuan Ye and Canhui Li and Hanyu Gao and Quansheng Wu and Chenlin Chai},
  year = {2026},
  eprint = {2612.26436},
  archivePrefix = {arXiv},
  primaryClass = {cond-mat.mtrl-sci},
  url = {https://arxiv.org/abs/2612.26436}
}
```
