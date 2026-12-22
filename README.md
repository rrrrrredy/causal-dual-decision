# causal-dual-decision

本项目研究 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 上的单 LoRA 双模决策。System 1 用一次 Prefill 读取选项概率，生成 0 个 Token。System 1.5 复用同一前缀状态，用最多 64 个额外 Token 做短推理，再次读取选项分布。两条路径共用因果语言主干和原生 LM Head。

**当前阶段为 W1-06B-Refresh-SFT，待 Colab 实测。** [强参考交叉诊断](results/week1.md#w1-06b-refresh-diag-实测与审定)的两项建议均达标，先做一次 100 步续训。扩量组 YELLOW 保留，偏好优化和独立验收继续暂缓。

### W1-06B-Refresh-SFT

[在 Colab 打开 06b_refresh_sft.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/06b_refresh_sft.ipynb)。选择 A100 80 GB，挂载原实验 Drive，运行唯一代码格。建议预留 45–60 分钟和 3 GiB 新增空间。

1. [固定配置](configs/w1_06b_refresh_sft.yaml)绑定诊断报告、8 个配对分片的上级清单、B2-scale 第 800 步权重及旧开发报告。先保留稀缺负题，仅在正题不足 300 时做最少替换。只从未曝光的 Train 组件中取新锚题。训练前对 1,600 个实际输入前缀分片保存冻结概率和对数概率。
2. 新建 AdamW，执行 100 步，每步 12 个锚题、3 条正草稿、1 条屏蔽生成损失的负草稿。第 50、100 步提交完整恢复点。断连后用相同代码和运行环境重新执行本格。已提交分片复用，未完成的训练从最近完整快照重放。请保持单写入会话。
3. 只评第 100 步，复用旧 Dev、Calibration、Routing 和父模型已保存的配对预测。按[预登记规则](results/week1.md#w1-06b-refresh-sft-预登记)分别检查原 13 项与 4 项强参考保护。报告位于 `MyDrive/causal_dual_decision/w1_06b_refresh_sft/<run_id>/w1_06b_refresh_sft_report.json`，同目录有 `manifest.json`、训练计划、参考分布、快照和预测。任何灯色都不会自动执行下一阶段。

### W1-06B-Refresh-Diag

[在 Colab 打开 06b_refresh_diag.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/06b_refresh_diag.ipynb)。选择 A100 80 GB，挂载保存原实验的同一 Drive，执行一格。建议预留 75–90 分钟和 0.5 GiB 新增空间。需要原始 Train 净池与工作集、扩量筛查清单、A2 第 250 步和 B2-scale 第 800 步的适配器。

1. 按[固定配置](configs/w1_06b_refresh_diag.yaml)排除原 4,000 题和全部历史筛查组件，在其余 Train 组件中自然抽取 1,024 题。裸底座和 B2-scale 共享短提示，各生成四条。另测原生前缀贪心和空思考。两套冻结参考器对同一批候选交叉评分。
2. 每 128 题分开提交两组生成结果和配对评分。中断后使用同一版本、同一 Drive 运行同一格。报告、清单与分片位于 `MyDrive/causal_dual_decision/w1_06b_refresh_diag/<run_id>/`。控制台显示报告路径、SHA-256 和建议。保持单写入会话。
3. 报告的 `paired_shards` 按顺序指向 8 个配对清单。每个清单同目录的 `candidates.jsonl` 保存原始 Train 行、组件、标签与软目标、三视图长度、两支 S1、十条候选的正文及完整评分后缀、闭合状态、双参考原始概率与收益、四格入选标签。后续可按 UID 与候选标签直接复用，无需重采。筛选结果使用标签，详见[预登记与决策口径](results/week1.md#w1-06b-refresh-diag-预登记)。

### W1-06B-scale

[在 Colab 打开 06b_scale.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/06b_scale.ipynb)。选择 A100 80 GB，挂载存放历史产物的同一个 Drive，运行一格。建议留出 2–3 小时及 8–10 GiB 空间。已载入干净底座的 A100 会话也可以运行这一格，复用 `r.model`、`tokenizer` 和 `revision`。

1. [固定配置](configs/w1_06b_scale.yaml)绑定 W1-02 净池、W1-06B 原角色清单和原报告。只打开净池中 Train 的分片。保留旧 4,000 题，新增 8,800 题，单底座依次使用 A2 复评裸底座草稿、B0 生成及评估负例。每片最多 160 题。抽样不使用 duel。
2. 仅从 A2 第 250 步起训一次。每 100 步保存完整恢复点，中间写入轻量回执和 FP32 主权重哈希。断连后在相同版本重新执行同一格，复用已提交的分片，训练从最近完整快照重放。避免多个会话同时写入。正常结束或 Python 异常退出时恢复并逐张量核对原适配器。
3. 仅第 800 步进入旧 Dev、Calibration、Routing。对照 B0、B1、B2 的历史预测。按[预登记规则](results/week1.md#w1-06b-scale-与-duel-预登记)评估未融合 S1.5 与 duel，只有 86/512 比例的源区冻结阈值参与绿灯判定。结论、各项检查、分片引用和对照表位于 `MyDrive/causal_dual_decision/w1_06b_scale/<experiment>/report/<run_id>/w1_06b_scale_report.json`，同目录保存 `manifest.json`。任何灯色都不会启动 W1-07。

### W1-06B-Gate

[在 Colab 打开 06b_gate_diag.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/06b_gate_diag.ipynb)。选择 CPU，运行一格并挂载已有 Drive。已运行 Oracle 的会话可以更新代码后直接调用 `src.gate_diag.run_w1_06b_gate()`。无需模型或分词器。

1. [固定回执](configs/w1_06b_gate.yaml) 绑定 B2 和 B1 第 250 步的 Dev 预检与 [Oracle 输入清单](configs/w1_06b_oracle.yaml)。只读取旧 Calibration 和 Routing 各 512 题、这两组的配对预测与冻结参数。全部使用未融合 S1.5，非自然闭合回退 S1。
2. 主门控为 B2 的 `ridge_interaction`。记 h 为原始 S1 熵除以 ln(K)，m 为原始前两名概率差，s 为两者之和。岭回归和收益正负分类器分别在原八维特征上增加 h²、m² 和 h(1−s)，仅在训练侧标准化，正则固定 10。两个无参数分数为 4h(1−h) 与 4p₁p₂。保留原岭回归、收益分类器、原始熵、校准熵和原始 Margin。
3. Routing 使用原温度及 488 个组件的原五折。双向迁移各自仅用源区拟合 T1、自然闭合 T2、标准化、门控和各预算阈值。源区按分数降序和 UID 的 SHA-256 升序取前 ⌊N × 预算⌋ 题的边界，同分规则一起迁移。反向使用临时 Routing 温度。目标区精确排序只作诊断。
4. 主表并排显示名义 20% 冻结阈值与精确 102 题回放，另存 10%、30%、50% 两套结果。各预算按目标区完整组件配对重采样 2,000 次，对照同列原岭回归。固定拟合及动作，随机期望匹配每次实际升级数，区间不覆盖重训与选型。20% 另报来源、四象限、原始归一化熵五个等宽区间及 K 分组的升级率、组内和已选条件平均收益。剔除检验整组移除已选题净收益之和最大的正贡献组件，不补选。
5. 详见[预登记判定](results/week1.md#w1-06b-gate-开发判定)。每次向个人 Drive 的 `causal_dual_decision/w1_06b_gate/<run_id>/` 原子发布 `w1_06b_gate_report.json` 和 `manifest.json`，回读校验 SHA-256。返回的 `["report"]["verdict"]` 包含判定与未达标项。逐题索引与分数仅保存在个人 Drive。

### W1-06B-Oracle

[在 Colab 打开 06b_oracle_diag.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/06b_oracle_diag.ipynb)。纯 CPU 会话挂载原 Drive 并运行一格。已有会话更新仓库后调用 `src.oracle_diag.run_w1_06b_oracle(tokenizer=tokenizer)`。冷启动仅需指定版本的 `tokenizer.json`，不加载模型。

1. 只读取 [固定清单](configs/w1_06b_oracle.yaml) 对应的旧 Calibration、Routing 两份 W1-02 工作集投影及 B0/B1/B2 配对预测和冻结参数。温度和自适应对数融合权重保持不变。原存档未逐题保存门控动作，按原五折、特征、惩罚和训练折阈值复算。逐一核对 30 组名义 20% 的实际题数、双收益和双正折数。
2. 两个分区分别报告未融合与自适应融合的校准硬 Brier 收益。按收益降序、UID 的 SHA-256 破同分，10/20/30/50% 分别强制选择 51/102/153/256 题。Top 5/10/20% 集中度按全体正收益总量归一化。按升级后实际答案划分 RR、WR、RW、WW，另保留未融合 WW 和固定 B0 WW。子群净损益按全升级计算。
3. 仅在 Routing 对比五个门控。折外阈值与精确回放分表，捕获率用同组、同融合、同实际题数的相对 Oracle 收益作分母。20% 阈值下额外报告命中前 102 题的数量、漏掉的正收益和误选损失。免费 S1 特征使用原始概率、两种温度的归一化熵以及提示长度。三组画像优先归入 Oracle 前 102 题，其次为已选亏损 WW/RW 和其余未选题，其余已选题只记数量。
4. 每个分区按完整去重组件配对重采样 2,000 次，各组共用抽样。固定预测和折外动作，每次按实际升级题数重算随机期望与 Oracle。区间反映开发集抽样波动，不覆盖重新训练或选型的变异。
5. 报告及 SHA-256 清单原子发布至 `MyDrive/causal_dual_decision/w1_06b_oracle/<run_id>/`。逐题数组使用 `index` 中的 UID 顺序，返回值 `["report"]["B2_review"]` 含 5 条 Calibration 和 10 条 Routing 的草稿原文。请将报告留在个人 Drive。

### W1-06B 对照与恢复

[在 Colab 打开 06b_stage_b_fix.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/06b_stage_b_fix.ipynb)。使用单张 A100 80 GB 和原有 Drive 产物。原 A100 会话更新仓库后调用 `src.stage_b_fix.run_w1_06b(r.model, tokenizer, model_revision=revision)`。干净会话执行 Notebook 唯一代码格。请保持单会话写入。

1. B0 复用 W1-04 第 250 步权重及 Dev 记录。只在原 Train 4,000 题上挖掘。按固定种子从原有成功草稿选 750 条。冻结 B0 对至多 896 道未入选题做部署格式贪心解码，优先原高难候选。从自然闭合、正文合格、B0 原始软 Brier 收益不大于零的记录中优先保留高置信错误与 WW。目标为 200 条 B0 自生成、50 条旧底座草稿。旧草稿先用 A2 记录筛选，再由 B0 在同一原题前缀下评分。单一来源不足时只用另一来源的合格负例补足，实际配比随报告保存。
2. 每题只训练一次，1,000 道双模题组件互异。B1、B2 使用同一份固定顺序和相同输入，从 A2 第 250 步分别初始化。250 次更新，每步含 12 道锚题及 3 正 1 负双模题。S1 的软目标 CE 对 16 题平均。草稿 CE 在每条成功草稿内按 Token 平均，再对 3 条取均值。负草稿的正文与闭合符均无生成标签，决策梯度仍通过这些上下文。S1.5 对 4 题的原始软目标计算 CE。B2 同时计算规范化 Brier。总损失为 `S1 + 0.5 × draft + 0.5 × (S1.5 CE + λ × Brier)`，B1 的 λ 为 0，B2 为 0.5。B1 与 B0 同时改变了双模题构成和生成监督，B2 与 B1 的差异只来自附加损失。
3. 两组完成训练后，按 W1-04 口径检查 Dev 512 的 S1 保持及前 256 题的缓存续写。仅在原 Calibration 512 拟合各自温度和融合，在原 Routing 512 复用 W1-06A 五折。分别统计各组 WW 和固定 B0 WW。闭合后原始最高概率仅在自然闭合错题上统计，另报高置信错题占全体的比例。开发比较不重开旧 Holdout，不访问任何新分区或外部集。
4. 产物保存在 `MyDrive/causal_dual_decision/w1_06b/<experiment>/`。采样与配对预测逐片提交。每组每 50 步保存 LoRA、AdamW、调度器和 RNG 的完整快照，中间每步写入带 FP32 主权重哈希的回执。重连后重跑同一格，自动从最后完整快照重放其后的更新。若 GPU 重放产生数值差异，记录 `replay_match=false` 并使用从完整快照重算的结果。已完成的组不重训。完整快照合计约 7.3 GB，另留分片和临时写入空间。
5. 入口在退出时还原未微调适配器及 RNG，打印 `w1_06b_report.json` 路径及报告和清单的 SHA-256。各组完整曲线与折外阈值见报告中的 `arms.<组名>.diagnostics` 所指清单。

### W1-06A 纯 CPU 开发诊断

[在 Colab 打开 06a_cpu_diag.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/06a_cpu_diag.ipynb)。CPU 会话运行一格即可。原 W1-05 会话也可更新代码后调用 `src.cpu_diag.run_w1_06a(tokenizer=tokenizer)`。每次在个人 Drive 的 `causal_dual_decision/w1_06a/<run_id>/` 发布 `w1_06a_report.json` 与 `manifest.json`，回读核对 SHA-256。报告含 Routing 草稿原文，请勿提交到仓库。

### W1-06A 的数据边界与决策规则

1. 只读 W1-05 的 Calibration、Routing 配对分片和温度。W1-02 仅从两个对应工作集提取标签、软目标、来源及索引。净池是行式 JSONL，盘点时流式校验文件哈希，Arrow 仅读出 ID 与组件。原分区按完整组件分配，三份选择清单用于剔除已曝光组件。另按原种子重建长度筛查顺序，报出连同超长筛除题组件一起剔除的保守余量。新题仍需另查长度与来源。诊断不打开任何 Holdout 预测、工作集标签、历史报告或 OpenDecisions。
2. 双温度沿用 W1-05，非自然闭合回退到 S1。固定两次都答错的题群，对比正确项和错误项的 Brier 贡献、正确项名次与熵。按来源、K 和归一化软目标熵分层。置信度分箱的可靠性与分辨率只描述 Top-1 正确性。按未融合的校准硬 Brier 收益升序抽查 Routing 中的 12 条 WW 草稿。
3. Calibration 512 最小化硬 Brier，拟合全局线性、全局对数及熵差自适应对数融合。自适应权重为 `sigmoid(a + b × (H1 − H15))`，熵除以 `log(K)`。Routing 512 比较原 S1.5 与三种融合，在同一组五折中隔离完整组件。门控只用 S1 两种温度的熵、间隔、最大概率、K 和提示长度对数。Margin 沿用 W1-05 原始概率间隔。两阶段模型用逻辑回归估计收益为正的概率，两组岭回归分别估计改善和损失幅度。
4. 只在训练四折上标准化、拟合并取预算阈值。按实际升级率计算组内均匀随机期望。两项收益分别等于 S1、匹配随机的硬 Brier 减策略硬 Brier。全局分配后拆报来源。六档折外阈值与精确回放分表，后者仅作描述。
5. A6 只用名义 20% 的折外阈值。实际升级率须大于零且不超过 20%，绝对收益为正，相对收益至少 0.002。开发筛选将稳定性定义为两项收益同为正的折至少三折，固定 WW 相对未融合 S1.5 的恢复在总体和至少三折为正。全部及升级子集的自然闭合平均权重均须大于 0.05，避免仅退回 S1。列出全部满足条件的组合，不自动选冠军。建议只决定下一步研究方向，不改原判，不自动执行训练或独立验收。

### 既有实验

[05_eval_routing.ipynb](notebooks/05_eval_routing.ipynb) 为 W1-05 冻结协议存档。W1-06A 不需要重跑该实验。

[在 Colab 打开 04_stage_b.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/04_stage_b.ipynb)。需已完成对应版本的 W1-02 和 W1-03。原 A100 页面可直接粘贴该代码格，新会话可执行同一格恢复。Train 采样和训练完成后才读 Dev。草稿、恢复点和预检报告都留在 Drive 的 `causal_dual_decision/w1_04/`。

跑完 W1-02 后，把 [03_stage_a.ipynb](notebooks/03_stage_a.ipynb) 的代码格粘贴到原 Colab 页面末尾。仅用 Train、Dev 和 Calibration，比较 Base、A1、A2、A3。恢复点和评测结果保存到 Drive 的 `causal_dual_decision/w1_03/`。运行结束恢复原模型状态。

[在 Colab 打开 01_smoke.ipynb](https://colab.research.google.com/github/rrrrrredy/causal-dual-decision/blob/main/notebooks/01_smoke.ipynb)

已有热会话可将 [02_data.ipynb](notebooks/02_data.ipynb) 的代码格粘贴到 01 的末尾。复用 `r.model` 和 `tokenizer`，只在 Colab 处理数据。工作集、预测分片和报告保存在 Drive 的 `causal_dual_decision/data_w1/`。重连后先恢复 01 的环境和底座，再执行相同入口。

## W1-01 复现与证据

1. 在 Colab 选择单卡 A100 或 H100 80GB，按顺序运行五个单元。模型权重只在 Colab 下载，无需训练数据。要求 Python ≥ 3.11、预装 torch ≥ 2.6。保留 torch，固定 `transformers==5.27.0`、`peft==0.22.0`。不需要 GitHub 私钥。若更新了已导入的依赖或源码 SHA，重启运行时后从 Cell 1 开始。
2. 报告记录 Git SHA、工作树状态、依赖、GPU、模型仓库版本 SHA 和 LoRA 完整路径。模型 revision 默认把 `main` 解析成 SHA。复现时可将配置中的 revision 固定到报告值。常态 BF16。FP32 对照禁用 TF32，在同一实例上切换实际计算精度并还原。该对照检验 FP32 计算下的缓存等价性，原始载入权重仍为 BF16。
3. 合成 128 题，四档真实 token 长度 × 四档选项数，每格 8 题。报告模板与 mask 核对、A–P 边界稳定性、相同草稿的完整重算与逐 Token 缓存对齐、交换草稿顺序的缓存隔离、混批行映射与物理压缩。选项分布在有效字母内归一化。全词表分配给有效选项的概率质量另报，不设数值下限。BF16 误差以每对读出的选项概率最大绝对差统计 P99，同时报告参考 top-2 间隔 ≥ 0.05 的翻转数和样本数。
4. Probe ④ 单独注入调度，验早闭合、自然闭合恰好用满预算、强制闭合。Probe ⑤ 不注入草稿，分别预热并串行测每档 128 个请求，升级数为 0、25、128。25/128 是实际比例。64 Token 含开闭标记与换行。最后可闭合的位置也进行真正贪心。报告含同步后的预填充、续写及总墙钟 P50/P95，逐步 CUDA 事件耗时、PyTorch 峰值 allocated/reserved（门槛用 allocated）和逐请求 forward 输入核对。墙钟包括读出和轻量观测开销，不包括事后核验或写盘。非升级请求的续写墙钟记零，并另报仅升级请求的统计。
5. 每次在 `MyDrive/causal_dual_decision/<run_id>/` 新建独立目录，写入 `w1_01_smoke_report.json` 后发布 `manifest.json`。以预期字节的 SHA-256 核对回读。旧结果不覆盖。G1 数值失败仍先尝试写报告，再报失败。G8 预检只证明当前挂载会话内的文件回读一致。跨会话持久性与断连恢复另行验收。

## 版本与导出边界

保留原生 `Qwen3_5ForConditionalGeneration`、视觉塔和官方配置，前向仅传文本。24 个 DeltaNet 层、8 个全注意力层中，LoRA 精确命中 200 个语言主干投影。仅 A/B 可训练，本轮不更新权重。Notebook 前向固定使用 [Transformers 5.27.0](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1816) 的 `cache` / `out.cache` 和非卸载模式的 [DynamicCache](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/cache_utils.py#L1265)。逻辑位置来自完整 mask，物理宽度读取首个全注意力层（索引 3）。压缩只改变批次轴。复制和重排辅助函数另识别 [5.3.0 的旧式四列表布局](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)，不据此承诺旧版前向兼容。

纯文本 `Qwen3_5ForCausalLM` 有省显存的潜力，但语言层键路径和配置层级不同，且会丢失视觉相关键。LoRA 白名单、合并后 Safetensors、模型配置及 tokenizer/processor 配套不能原样互换。[vLLM 注册表](https://github.com/vllm-project/vllm/blob/b6ff8524606d4be4717880298c7301a5973285b6/vllm/model_executor/models/registry.py) 与 [llama.cpp 转换器](https://github.com/ggml-org/llama.cpp/blob/40bf3642bf08b0d5ce1fed293178cdd9bb65b0b3/conversion/qwen.py#L761) 均注册了两类模型。实际合并、转换、加载和服务端缓存复用留待导出阶段验证。

## Week 1 止损门

| 门 | 验收条件 |
|---|---|
| G1 | 五探针逐项合格。模板与边界一致。FP32 16 题最大误差 `<1e-4`，BF16 128 题 P99 `≤0.005` 且高间隔零翻转。草稿交换零污染。混批压缩按同一 BF16 标准对齐。真实在线无前缀重算、逐题 `≤64`、20% 档平均 `≤12.8`、峰值 `≤68 GiB`。 |
| G2 | 真实决策集在 64 Token 内自然闭合率 ≥95%，且改对题多于改错题，或在满足同一闭合率条件下获得明确的净概率收益。 |
| G3 | 按真实增益选出 20% 题目的理论上界（Oracle）使全集 Brier 改善 ≥0.005。 |
| G4 | 20% 预算可部署门控的 Brier 优于随机 ≥0.002。 |
| G5 | Stage B 后 S1 准确率下降 ≤1 个百分点，Brier 恶化 ≤0.005。 |
| G6 | 翻转下降、准确率无显著退化，并与规范选项排序对照。 |
| G7 | 相对全量短思考省时，同时质量优于 S1。 |
| G8 | 许可、去重、恢复均通过。本轮仅做 Drive 写入预检。 |

Brier 取 `0.5 × Σ(pᵢ − qᵢ)²`。上表记录原始门槛。[Week 1 记录](results/week1.md) 保留 G1 修订意见与 G2–G7 正式裁决。G8 的完整断连恢复仍待验证。

本仓库代码采用 [Apache-2.0](LICENSE)。第三方模型和数据遵循各自授权。
