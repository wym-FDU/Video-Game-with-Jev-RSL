# JEV-Arena：Jev + RSL 玩延迟敏感游戏

复旦 AI 课程大作业 PROJECT-8（Play Video Game with JEV + RSL）。王一鸣，26213040033。

项目让一个 Jev 风格的 System-One 决策模型实时玩游戏。模型对类型化问题（Choice / Score / Noul）直接返回概率和置信度，单次决策不到 1 ms。它通过递归自学习（RSL）从随机水平逐代变强。玩法上有两种游戏：

- 实时俄罗斯方块：思考期间方块继续下落，答得慢就来不及落到目标位置。另有一个更难的“上涨垃圾行”基准。
- 双陆棋：带走子时钟。

慢而强的 System-Two（前瞻搜索、本地 Qwen2.5 1.5B/7B）只在 Jev 不确定、而且时间来得及时才被调用。调用与否由一个感知截止时间的路由器决定，它的阈值 τ 由 UCB 老虎机学习。这与 HW1/HW2 的 ModelRouter RSL 是同一个思路。

全部在一台 Apple-silicon Mac 上本地运行，不需要任何云端 API。设计细节见 [DESIGN.md](DESIGN.md)；完整结果见 `../deliverables/` 下的报告和 PPT。

## 安装

```sh
python3 -m venv ../.venv
../.venv/bin/pip install -e '.[dev,docs]'      # 国内网络可加 -i https://pypi.tuna.tsinghua.edu.cn/simple
# 本地 LLM（System-Two 对照组），约 5 GB；国内可设 HF_ENDPOINT=https://hf-mirror.com
../.venv/bin/python -c "from huggingface_hub import snapshot_download as d; [d(r) for r in ('mlx-community/Qwen2.5-1.5B-Instruct-4bit','mlx-community/Qwen2.5-7B-Instruct-4bit')]"
```

## 常用命令

```sh
../.venv/bin/python -m pytest -q                         # 快速测试（slow 标记默认跳过；-m slow 运行真实 LLM 测试）
../.venv/bin/python -m jev_arena.rsl.tetris_rsl --run-id demo --quick        # 几分钟内看到 Jev 从随机变强
../.venv/bin/python -m jev_arena.rsl.backgammon_rsl --run-id demo --quick
../.venv/bin/python -m jev_arena.rsl.loop runs/tetris/demo                    # 查看各代晋升/拒绝记录
../.venv/bin/python -m jev_arena.web.server --port 8765  # 本地实时观战页面（仅绑定 127.0.0.1，无认证）
scripts/reproduce.sh train tetris backgammon shared      # 报告中的全部训练与实验（数小时）
```

每个实验都可以单独运行：`python -m jev_arena.experiments.<e1_latency|e2_realtime|e3_curves|e4_calibration|e5_router|e6_blitz|e7_interface|bg_diagnosis|demo> [--quick]`。完整结果写入 `results/`，`--quick` 的结果写入 `results/quick/`，图片写入 `figures/`。

## 目录

```
jev_arena/jev.py          类型化决策契约：Choice / Score / Noul，DecisionEngine
jev_arena/games/          实时俄罗斯方块、双陆棋规则引擎与特征编码
jev_arena/engines/        random、启发式、2 层/深度搜索、Jev（System-One）、MLX 本地 LLM、远程 /v1/systemone 适配器
jev_arena/rsl/            RunStore、配对统计门控、路由器与 UCB 老虎机、通用代际循环、两个游戏的 RSL 插件
jev_arena/experiments/    E1–E7、诊断与演示脚本（每个结果文件记录机器负载、种子、模型代数与哈希）
jev_arena/viz/ web/       绘图风格、棋盘渲染、本地实时观战页面
runs/                     训练产物（registry.json 记录每一代的指标、门控结论、权重 sha256）
```

## 说明与局限

- 没有拿到官方 TypeSafe Jev 的接口，所以这里的 Jev 是本地训练的替代模型，契约与 Jev 相同。`engines/remote_systemone.py` 可以对接真实的 System-One 端点，但这部分只用模拟服务器测试过。
- 实验期间机器同时在跑其他无关的高负载任务，负载最高约 200。因此：
  - CPU 引擎的延迟按 CPU 时间报告，近似空载时的墙钟时间；
  - LLM 运行在 GPU 上，只能按负载下的墙钟时间报告，应视为上限；
  - 实时实验回放实测的延迟分布（trace-driven），结果可以复现。
- 俄罗斯方块的旋转踢墙简化为水平 ±1；双陆棋没有加倍骰（doubling cube）。
