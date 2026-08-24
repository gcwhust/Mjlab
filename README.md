# Mjlab

基于长沙麻将规则的四人纯强化学习项目。当前唯一训练路线是 Suphx 风格的
Oracle Learning：网络从随机参数开始，在自博弈中先使用完整隐藏信息，再逐步关闭牌墙
顺序、牌墙组成和其他三家暗手，最终得到只能读取公开信息的策略。

## 环境

所有 Python、测试、训练和回放命令必须在独立 Conda 环境中运行：

```bash
conda activate gcw_mjlab
bash scripts/test.sh
```

项目不会读取旧 v8 checkpoint、DAgger 数据、教师动作或候选牌评分。旧实验只保留在
`experiments/`和`history/`中作为历史审计记录，不属于当前训练依赖。

## 当前训练算法

- 四个座位共享同一套 Actor–Critic 参数；
- 网络同时控制出牌、吃、碰、杠、补张、过和海底选择；
- 强制胡、起手胡、合法动作和计分由规则引擎负责；
- Actor 输入公开状态、三组可关闭的 Oracle 状态和显式 presence mask；
- Oracle 组为：其他三家暗手、剩余牌墙组成、牌墙未来顺序；
- Policy 输出309维全局动作，非法动作始终被 mask；
- Value 预测当前座位的8局最终净分；
- 每个小局的净分只在该局中最后一个有效决策处结算一次；随后以
  `gamma=0.995`、`lambda=0.95` 的 GAE 沿整场8局反传，而不是把最终净分复制给每一步；
- PPO 默认使用2个 epoch、4096 条 minibatch、clipped policy loss、value loss、entropy
  和梯度裁剪；
- worker 进程在整个训练过程常驻，每个 worker 可维护1–4个环境；它们不访问CUDA，
  并通过共享内存写入公开状态和压缩 Oracle 状态（`uint8`），Pipe 只传递槽位和动作；
- 主进程采用 pinned-memory 非阻塞传输与 BF16，在单张GPU上异步批量推理并将动作送回对应环境；
- 牌墙编码可切换 `--wall-encoder gru` 或 `--wall-encoder conv`，用于可复现实验对比。
- 默认启用 `--freeze-policy-per-rollout`：一个 rollout 中每个环境只打完一局，全部环境均
  使用同一份冻结策略；全部结束后才统一执行一次 PPO 更新。此模式下更新批量由
  `workers × environments_per_worker` 决定，`matches_per_update` 不参与冻结批次大小。

默认训练阶段：

```text
完整Oracle
  → 关闭牌墙顺序
  → 关闭牌墙组成
  → 关闭对手暗手
  → 完全公开信息继续训练
```

只有三组 Oracle 保留率全部为0的 checkpoint 才能作为最终部署模型。训练初期可不启用
schedule，先验证完整 Oracle 是否能够学习。

## 冻结 rollout 与 Oracle 联赛

训练默认以“局级冻结策略”采样：一个 rollout 内所有环境只使用同一版本参数，各自完成
一局后才统一 PPO 更新，避免将旧策略动作混入当前更新。

Oracle 基础预训练完成后，使用联赛自博弈继续强化：50% 对局由最新模型四家自博弈，50%
由两家最新模型对两家冻结历史模型组成；座位随机轮换，且只有最新模型两家的轨迹写入
PPO buffer。历史模型仅作为对手，不接收梯度。

当前阶段 1 的启动方式如下（以已有 Oracle checkpoint 作为初始模型和首个历史对手）：

```bash
CUDA_VISIBLE_DEVICES=0 mjlab train-oracle-learning \
  --updates 1360 \
  --rounds-per-match 1 \
  --workers 64 \
  --environments-per-worker 4 \
  --freeze-policy-per-rollout \
  --historical-checkpoint experiments/基础实验/checkpoints/update-000360.pt \
  --mixed-league-probability 0.5 \
  --resume-checkpoint experiments/基础实验/checkpoints/update-000360.pt \
  --no-oracle-schedule \
  --name oracle-league-stage1
```

训练损失、熵和绝对净分不能证明模型变强。模型晋级必须在固定种子、新旧各两家、交换全部
座位组合的独立评测中，以新模型两家合计平均净分、胜平负和 95% 置信区间判断。

## 启动训练

完整 Oracle 冷启动：

```bash
CUDA_VISIBLE_DEVICES=0 mjlab train-oracle-learning \
  --updates 10000 \
  --matches-per-update 64 \
  --workers 64 \
  --environments-per-worker 1 \
  --hidden-size 256 \
  --device cuda:0 \
  --max-training-hours 1 \
  --no-oracle-schedule \
  --name oracle-bootstrap-v1
```

验证训练管线后，启用完整 dropout 课程：

```bash
CUDA_VISIBLE_DEVICES=0 mjlab train-oracle-learning \
  --updates 10000 \
  --matches-per-update 64 \
  --workers 64 \
  --environments-per-worker 1 \
  --device cuda:0 \
  --oracle-schedule \
  --name oracle-guiding-v1
```

实验自动创建：

```text
experiments/YYYYMMDD-HHMMSS_实验名/
├── logs/          TensorBoard事件
├── checkpoints/   latest及定期checkpoint
├── evaluation/
├── replays/       JSONL、HTML和MP4
└── curves/        导出的训练曲线
```

查看TensorBoard：

```bash
bash scripts/tensorboard.sh
```

## 生成完整牌局视频

训练期全知 Oracle 回放：

```bash
mjlab simulate-oracle-policy \
  --checkpoint experiments/实验目录/checkpoints/latest.pt \
  --oracle \
  --seed 20260824 \
  --output experiments/实验目录/replays/oracle-round \
  --video
```

公开信息模式回放：

```bash
mjlab simulate-oracle-policy \
  --checkpoint experiments/实验目录/checkpoints/latest.pt \
  --no-oracle \
  --seed 20260824 \
  --output experiments/实验目录/replays/public-round \
  --video
```

回放继续使用无边框麻将图片，并保留每次出牌者、手牌、副露、牌河和终局信息。

## 性能与验证

无网络的多进程环境实测：

| Worker | 小局/秒 |
|---:|---:|
| 1 | 17.36 |
| 8 | 100.94 |
| 16 | 178.17 |
| 32 | 231.33 |

这只是规则环境上限；实际训练吞吐同时受到GPU推理、IPC和PPO更新影响。训练日志记录：

- `rollout/decisions`；
- `rollout/rounds_per_second`；
- `rollout/mean_inference_batch`；
- `loss/policy`和`loss/value`；
- `policy/entropy`；
- 三组 Oracle keep rate；
- 平均绝对净分。

2026-08-24 的 RTX 5090、隐藏层64、1环境/worker、BF16实测（单次更新，作为吞吐基准而非棋力评估）：

| 配置 | 小局/秒 | 平均推理批次 |
|---|---:|---:|
| 48 worker，GRU | 14.35 | 28.58 |
| 48 worker，1D Conv | 14.03 | 29.17 |
| 64 worker，GRU | 15.92 | 40.58 |

当前选择64 worker + GRU：吞吐最高，且GRU保留牌墙顺序表达；48与64的实验目录均已按时间保存在 `experiments/`。

规则压力测试和历史索引：

```bash
mjlab validate-rules --games 1000
mjlab archive-history --workspace .
```

## 开发原则

1. 规则正确性优先于训练速度。
2. 所有随机过程必须能用种子复现。
3. 四家累计分数必须为零。
4. 模型不能执行非法动作。
5. 不使用教师标签、人工动作排名或旧策略初始化。
6. Oracle 信息必须由独立编码和 presence mask 控制。
7. 正式模型必须在 Oracle keep rate 为0时独立评测。
8. 所有训练、checkpoint、曲线和视频按时间归档。
