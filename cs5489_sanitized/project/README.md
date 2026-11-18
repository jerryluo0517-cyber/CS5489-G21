# 脱敏副本使用说明

此副本保留代码、数据、模型及经过路径脱敏的历史实验结果。没有复制登录令牌、虚拟环境、Git 历史和下载缓存；仅保留 `.hf-cache/initial/openai.pt` 初始权重。

从本文件所在的 `project/` 目录执行命令。历史 JSON、日志中的项目路径已改成相对此目录的路径；它们是历史记录，并不表示已经在副本重跑。

首次使用：设置 `PYTHON_BOOTSTRAP` 为 Python 3.10+ 解释器，然后执行 `bash scripts/setup_env.sh`。GPU 执行脚本也支持 `CS5489_PYTHON` 指定现有兼容环境。

提交任务前，在终端设置 `SCC_WORKSPACE_ID`、`SCC_PARTITION_ID`、`SCC_RESOURCE_PREFIX`。真实值应只保存在此目录之外的私人配置文件中；先 `source` 该文件，再运行原有提交命令。缺少配置时脚本会提前退出。Mac 同步还需设置 `CS5489_REMOTE_PROJECT_DIR`，明确指定目标目录。

原始项目保持不变。新运行仍可能在日志中记录实际路径，重新分享前需要再次检查；不要将令牌或私人配置放入此副本。

---

# Linux 开发机与 SCC 计算集群运行

**统计复核：[配对显著性检验报告](reports/significance/显著性检验报告.md)**，含 135 项配对比较、置信区间与数值敏感性检查。

**最新完整对比：[Flickr30k 与 Winoground 全量结果](全量实验对比.md)**，包含 E0、E1、E2、E3、E3_2 和官方 CLIPS+CLIC，以及 CSV/JSON 导出。

全量实验的执行顺序、提交命令、状态检查、离线数据准备和故障排查见 [集群实验提交与检查指南](集群实验提交与检查指南.md)。

当前开发机是 Linux x86_64 登录容器，无 GPU；默认 python3 是 Python 3.7，不能用于本项目。
使用 `PYTHON_BOOTSTRAP` 指定计算节点也能访问的 Python 3.10+ 解释器，创建独立 `.venv`，不继承其他项目的 site-packages。此副本没有默认的私人解释器路径。

2026-11-14 验证：依赖检查、三份数据清单及划分去重、CPU CLIP 前向/反向、
Mac 普通微调权重在 Linux 的严格加载、Gradio 界面构建、命令入口与 shell 语法均通过。
随后已在 SCC 分配到 L40S；首次全量任务因节点无外网而失败，现已修复初始权重离线加载。
2026-11-15：E2 全量训练、E3 的 3,000 对拼图训练及两组全部测试已成功完成；E0 同环境基线已补齐。
详细核验和解读见 [E2/E3 实验报告](reports/e2_e3_20261114/结果与分析.md)。

```bash
cd .
bash scripts/setup_env.sh
.venv/bin/python scripts/check_env.py --device cpu --no-model
.venv/bin/python scripts/prepare_model.py   # 开发机联网下载初始 CLIP，供计算节点离线读取
bash scripts/submit.sh check --random-init   # 无需下载权重的 GPU 前向/反向检查
bash scripts/submit.sh check                 # 离线预训练权重检查
bash scripts/submit.sh baseline
bash scripts/submit.sh plain --train-limit 3000 --val-limit 500 --epochs 3 --seed 5489
bash scripts/submit.sh hard --train-limit 3000 --val-limit 500 --epochs 3 --seed 5489
bash scripts/submit.sh clic --pairs 1000 --epochs 2 --seed 5489
```

计算节点没有外网。先在开发机执行 `scripts/prepare_model.py`，将原始 OpenAI 权重保存为
`.hf-cache/initial/openai.pt`；提交脚本会预检查该文件，并显式传给计算节点离线加载。
`check` 在 GPU 节点加载初始 CLIP，验证前向和反向。
`--random-init` 只验证随机初始化架构的 CUDA 计算，不验证预训练权重或指标。可以设置
`CS5489_INITIAL_CHECKPOINT=/绝对路径/初始CLIP权重` 使用本地初始权重。
模型下载缓存为项目下 `.hf-cache`。Winoground 需先在开发机用已获授权账号执行 `.venv/bin/python scripts/prepare_winoground.py`，
生成 `data/winoground/READY.json` 后才能提交；评测直接读取本地数据，不依赖 Hub 缓存。
账号令牌不要写进配置文件。

每次提交单独生成 `runs/<阶段>_<时间>_<进程号>/`，包含 `job.log`、实际环境清单、
`results/`、`checkpoints/` 和 `cache/`；各次实验独立保存。
可通过 `CS5489_RUN_DIR=/绝对路径/新实验目录` 指定产物位置。
请勿让两个作业写入同一个目录。

训练后评估指定权重：

```bash
bash scripts/submit.sh baseline --checkpoint /绝对路径/runs/某次plain实验/checkpoints/plain_text_tower_best.pt
bash scripts/submit.sh winoground --checkpoint /绝对路径/runs/某次plain实验/checkpoints/plain_text_tower_best.pt
squeue --workspace-id ${SCC_WORKSPACE_ID} -a
```

提交前必须设置 `SCC_PARTITION_ID`、`SCC_WORKSPACE_ID`、`SCC_RESOURCE_PREFIX`，脚本使用资源 `${SCC_RESOURCE_PREFIX}.1`。此副本不提供真实集群默认值，当前训练为单卡实现。
开发机与计算节点共享 `<SHARED_STORAGE>`，修改代码后直接提交路径即可，无需 scp。
若从 Mac 增量同步，请排除本地环境和集群产物（目标使用已配置的开发机 SSH 别名）：

```bash
export CS5489_REMOTE_PROJECT_DIR=/path/to/remote/project
bash scripts/sync_from_mac.sh DEV_MACHINE
```

请将示例目标目录改为实际位置；目标目录未设置时同步脚本会退出。
不要用旧 Mac 源码同步覆盖此处已修改的代码；先将本次代码改动同步回本机。
Mac 的 `requirements-lock.txt` 仅保留为历史记录；Linux 使用 `requirements-linux.txt`，
安装成功后生成 `requirements-linux-lock.txt`。安装无需 GPU，运行 CUDA 则必须在计算节点。
开发机 CPU 上只做检查或演示：`.venv/bin/python app.py`，默认绑定 `127.0.0.1:7860`。

完整数据现已提取：训练 29,000 图、验证 1,014 图、测试 1,000 图；旧的 3,000/500 小规模清单仍保留。
需要全量时使用 `.venv/bin/python baseline.py extract --split train` 等命令先准备数据，
训练时指定 `--train-limit 0 --val-limit 0` 使用完整划分（需先提取完整 validation）。



当前实验分数与原始记录索引统一见 [开发机与集群结果记录](开发机与集群结果记录.md)。旧 Mac 指标 JSON 和独立结果报告已删除；仅以 `runs/` 下 Linux/CUDA 结果为准。


官方 CLIPS + CLIC ViT-L/14 的 Winoground 测试已完成，独立记录见 [官方模型评测](reports/official_clic_winoground/结果与协议.md)。该模型架构与 E0～E3_2 不同。
