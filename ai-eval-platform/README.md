# ai-eval-platform

> 一个把 RAG 与 Agent 评测统一起来的通用评测平台。
> 目标：让「AI 应用的质量」变成可量化、可回归、可门禁的工程指标，而不是靠人肉点点点。

---

## 1. 这个项目解决什么问题

传统测试断言的是「确定的输出」（等于某个值、返回 200）。
AI 应用的输出是概率性的：同一句话问两次，答案措辞可能不同。
所以评测必须换一套方法论：

| 维度 | 传统测试 | AI 评测 |
|------|----------|---------|
| 判定依据 | 精确相等 | 规则断言 + 语义打分 |
| 稳定性 | 100% 确定 | 概率性，需要多次采样 |
| 成本 | 几乎为零 | 调模型要花钱，必须分层 |
| 回归 | diff 输出 | diff 指标 + 基线对比 |

本平台把评测拆成 **L1（确定性断言）** 和 **L2（LLM 裁判语义打分）** 两层，
再叠加 **基线对比** 和 **发布门禁**，形成一条完整的质量流水线。

---

## 2. 目录结构

```
ai-eval-platform/
├── run_eval.py              # 统一入口：跑评测 + 出报告 + 门禁
├── core/
│   ├── base.py              # BaseEvaluator 抽象基类 + CaseResult + L1/L2 编排
│   ├── runner.py            # 加载用例 -> 校验 -> 执行 -> 汇总
│   ├── report.py            # 生成报告（分类统计 / 检索指标 / 延迟 / 成本）
│   ├── baseline.py          # 基线加载 / diff / 归档
│   └── gate.py              # 三道发布门禁
├── evaluators/
│   ├── rag_eval.py          # RAG 评测器（检索命中 + deepeval 语义指标）
│   └── agent_eval.py        # Agent 评测器（工具调用断言 + GEval 行为打分）
├── datasets/
│   ├── rag_cases.jsonl      # RAG 用例
│   ├── agent_cases.jsonl    # Agent 用例
│   └── commonset.jsonl      # 公共用例
├── scripts/
│   ├── ci_smoke.py          # CI 冒烟：格式校验 + gold_chunks 存在性（零成本）
│   └── gate_check.py        # 独立门禁判定（供 CI 单独一步调用）
├── reports/
│   ├── report.json          # 最新一次报告
│   ├── baseline.json        # 门禁基线（提交进 git）
│   └── history/             # 历史报告归档
├── requirements.txt         # 全量依赖（跑 L2 用）
└── requirements-ci.txt      # 轻量依赖（跑 CI 冒烟用）
```

---

## 3. 核心架构：L1 / L2 两层评测

### 3.1 一次用例的执行流程

```
run_case(case, mode)
   |
   +- 1. call_system(case)        # 真实调用被测系统，拿到 actual
   |        RAG  -> pipeline.query_stream()
   |        Agent-> TicketAgent.handle()
   |
   +- 2. check_l1(case, actual)   # 确定性断言（纯规则，不调裁判）
   |        命中 gold_chunks？关键词在不在？工具调对没？
   |        +- 不通过 -> 直接判 fail，跳过 L2（省钱）
   |
   +- 3. check_l2(case, actual)   # LLM 裁判语义打分（花钱）
            deepeval 指标：relevancy / faithfulness / recall ...
```

> **重要澄清（很多人会误解）：**
> L1 的「零成本」指的是 **不调用 LLM 裁判**，而不是不调用被测系统。
> `call_system()` 在 `check_l1()` 之前执行，所以跑 L1 仍然要真实调用 SUT：
> - RAG：要加载 bge 向量模型 + FAISS 索引（重依赖），配了 `LLM_API_KEY` 还要真实生成（花钱）；
> - Agent：直接调 `TicketAgent.handle()`，必然走真实 LLM（花钱）。
>
> 真正零成本的只有 `scripts/ci_smoke.py`：它**不调 `call_system`**，只做格式校验和 gold 查表。

### 3.2 三种运行模式

| 模式 | 采样次数 | L1 | L2 | 用途 |
|------|----------|----|----|------|
| `explore` | 1 | 是 | 跳过 | 开发期快速看检索命中，省钱 |
| `deep` | N（默认 3） | 全部通过才进 L2 | 分数集聚合 | 上线前深度评估，抗随机性 |
| `regress` | 1 | 是 | 单次判定 | **CI 门禁默认模式**，稳定可复现 |

> 门禁为什么用 `regress` 而不是 `deep`？
> `deep` 采样 N 次成本翻 N 倍且结果有随机性，适合人工深度评估；
> `regress` 单次 + 温度 0，结果稳定，适合每天在 CI 里跑、和基线比。

### 3.3 L2 判定口径：为什么用中位数 + 通过率

LLM 裁判打分本身有波动。如果要求「每次都必须 >= 阈值」，会频繁误报。
所以 `aggregate_l2()` 的判定是：

```
通过 = (中位数 >= 阈值)  OR  (达标次数 / 总次数 >= 66%)
```

用中位数而不是均值，是为了避免一个极端低分把整体拉垮；
叠加通过率兜底，是为了容忍偶发抖动。

---

## 4. 三道发布门禁

`core/gate.py` 定义了三道门禁，任何一道不过就阻断发布：

1. **零容忍分类必须全绿**：`critical_categories` 里的用例（如安全、拒答）一条都不能挂。
2. **总通过率 >= 门槛**：默认 90%（`--min-pass-rate`）。
3. **相比基线零退化**：`diff_vs_baseline.regressions` 必须为空。

> 为什么要有「基线对比」？
> 只看绝对通过率会漏掉「悄悄变差」：今天 92%、昨天 95%，虽然都过 90%，但退化了 3 个点。
> 基线对比专门抓这种回归。

---

## 5. 快速开始（本地）

### 5.1 安装依赖

```bash
# 只跑 CI 冒烟（轻量，不装 torch/faiss）
pip install -r ai-eval-platform/requirements-ci.txt

# 跑完整 L1/L2 评测（全量依赖）
pip install -r ai-eval-platform/requirements.txt
```

### 5.2 配置密钥

在 `ai-eval-platform/.env` 写入（参考各子项目的 `.env.example`）：

```
LLM_API_KEY=sk-xxx
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
LLM_TEMPERATURE=0
```


### 5.3 本地跑评测

> **重要：RAG 与 Agent 的报告、基线必须分开存放。** 两个系统的用例数、成本、失败域都不同，混在一份报告里会导致基线互相覆盖、通过率被平均掉、失败无法定位。目录约定：
>
> ```
> reports/
> ├── rag/
> │   ├── report.json      # RAG 最新报告
> │   ├── baseline.json    # RAG 基线
> │   └── history/         # RAG 历史归档
> └── agent/
>     ├── report.json      # Agent 最新报告
>     ├── baseline.json    # Agent 基线
>     └── history/         # Agent 历史归档
> ```
>
> 目录不需要手动创建，`archive_report()` 里的 `mkdir(parents=True, exist_ok=True)` 会自动建。

```bash
cd ai-eval-platform

# 1) 零成本冒烟：只校验用例格式 + gold_chunks 是否存在（不调模型、不花钱）
python scripts/ci_smoke.py --cases datasets/rag_cases.jsonl --check-gold
python scripts/ci_smoke.py --cases datasets/agent_cases.jsonl --check-gold

# 2) 只跑 L1（explore 模式）：会真实调用被测系统，但跳过 LLM 裁判
python run_eval.py --cases datasets/rag_cases.jsonl --mode explore

# 3) 回归门禁（regress 模式）：L1 + L2 单次判定，对比基线
python run_eval.py --cases datasets/rag_cases.jsonl --mode regress \
  --baseline reports/rag/baseline.json \
  --min-pass-rate 0.90

# 4) 深度评测（deep 模式）：每条用例采样 N 次，看稳定性
python run_eval.py --cases datasets/rag_cases.jsonl --mode deep

# 5) Agent 同理，只是换 --cases / --baseline
python run_eval.py --cases datasets/agent_cases.jsonl --mode regress \
  --baseline reports/agent/baseline.json \
  --min-pass-rate 0.85

# 6) 单独跑门禁判定（CI 里 eval 与 gate 拆成两步，本地也可以拆开跑）
python scripts/gate_check.py --report reports/rag/report.json --min-pass-rate 0.90
python scripts/gate_check.py --report reports/agent/report.json --min-pass-rate 0.85
```

> 提示 0：`--out` 可省略。不传时按 `--cases` 自动推导为 `reports/<系统名>/report.json`（`datasets/rag_cases.jsonl` → `reports/rag/report.json`，`datasets/agent_cases.jsonl` → `reports/agent/report.json`），与 CI 路径一致。需要自定义路径时再显式传 `--out`。
>
> 提示 1：`--min-pass-rate 0.0` 表示「只出报告、不因通过率失败」，用于先上传报告再单独判定。
>
> 提示 2：`--no-block-on-regression` 表示「即使相对基线有回退也不让 `run_eval.py` 返回非 0」。**CI 里必须加**，否则 `run_gates()` 的门禁 3 会让「只出报告」那步失败，违背「永不失败」的设计。门禁判定完全交给 `gate_check.py`。
>
> 提示 3：`datasets/commonset.jsonl` 是 RAG + Agent 的合集（93 条），**仅用于本地快速看整体健康度或演示**，不要用于维护基线或 CI 门禁。

---

## 6. CI/CD 设计：为什么这样分层

### 6.1 四个 job 的职责与成本

| Job | 跑什么 | 依赖 | 成本 | 失败是否阻塞合并 |
| --- | --- | --- | --- | --- |
| `lint-cases` | `ci_smoke.py` 校验用例格式 + gold_chunks 存在性 | `requirements-ci.txt`（轻量） | 秒级、零成本、无 secret | 是（硬门禁） |
| `smoke-l1` | 同上，覆盖 agent 用例集 | `requirements-ci.txt` | 秒级、零成本 | 是（硬门禁） |
| `eval-rag` | `run_eval.py --cases rag_cases.jsonl --mode regress` 真实跑 RAG 的 L1+L2 | `requirements.txt`（全量：torch/faiss/bge/deepeval） | 分钟级、花钱、需 secret | 是（内部再拆 eval + gate 两步） |
| `eval-agent` | `run_eval.py --cases agent_cases.jsonl --mode regress` 真实跑 Agent 的 L1+L2 | `requirements.txt`（全量） | 分钟级、更慢更贵、需 secret | 是（内部再拆 eval + gate 两步） |

> 关键 1：**只有 `eval-rag` / `eval-agent` 需要全量依赖和 secret**。前两个 job 用 `requirements-ci.txt`，不装 torch/faiss，因此 fork PR 也能跑。
>
> 关键 2：**`eval-rag` 与 `eval-agent` 都只 `needs: smoke-l1`，彼此不依赖，所以并行跑**。总耗时 = max(RAG, Agent)，不是相加。两者各自维护 `reports/rag/` 与 `reports/agent/` 下的报告和基线，互不干扰。
>
> 关键 3：**阈值不同** —— RAG 用 `--min-pass-rate 0.90`，Agent 用 `0.85`。Agent 涉及多轮 ReAct 循环与工具调用，天然更难稳定，阈值定太高会天天红。

### 6.2 防止 CI 退化成「每天红一次的噪音」——五个机制

这是 AI 评测接 CI 最容易翻车的地方。评测本身有随机性（LLM 温度、检索召回波动），如果直接把「通过率 100%」当门禁，结果就是天天红、没人看、最后被关掉。本项目的对策：

**① 分层门禁：零成本的先跑，花钱的后跑**

- `lint-cases` / `smoke-l1` 是**确定性**的（格式 + gold 查表），永远稳定，作为第一道硬门禁；
- `eval-rag` / `eval-agent` 才是概率性的，放在最后，且都用 `needs: smoke-l1` 串起来——前面挂了就不烧钱。

**② 阈值门禁，不是 100% 门禁**

- 用 `--min-pass-rate 0.90` 而不是要求全绿。AI 系统天然有长尾，90% 是「质量水位」，不是「完美」；
- 关键类别（`critical_categories`）才要求 100% 全绿，其余允许少量波动。

**③ 基线对比：只对「回退」报警，不对「绝对分数」报警**

- `diff_reports()` 比较当前 vs `baseline.json`，只有 `regressions`（原本过、现在挂）才失败；
- 这样即使整体水位在 88%~92% 之间抖动，只要没有「新挂的用例」，CI 就是绿的——噪音大幅下降。

**④ 并发取消 + 超时：不让旧任务污染新结果**

- `concurrency: cancel-in-progress: true`：同一分支连推两次，自动取消上一次，避免旧报告覆盖新报告；
- `timeout-minutes: 45`：模型卡住/索引重建异常时，任务会被强制终止，不会挂几小时。

**⑤ eval 与 gate 拆两步：报告先落地，再判定**

- 第一步 `run_eval.py --min-pass-rate 0.0 --no-block-on-regression` 只出报告、永不失败；
- 第二步 `gate_check.py` 单独判定，这里才允许失败。

**为什么拆开？**（注意：不是为了「让报告能上传」——上传那步有 `if: always()`，合成一步也能上传）

1. **失败可区分**：`Run eval` 红 = 评测本身崩了（模型调不通 / 索引坏了）；`Gate check` 红 = 评测跑完了但质量不达标。合成一步，两种失败在页面上长得一模一样，你分不清该修基础设施还是修模型。
2. **门禁可复用**：`gate_check.py` 能脱离 CI 单独跑，换阈值不用重跑评测（省时间省钱）。
3. **职责单一**：`run_eval.py` 生产数据，`gate_check.py` 消费数据做决策。

> 注意 `--no-block-on-regression`：`run_eval.py` 内部会调 `run_gates()`，其中门禁 3（基线回退）默认阻断。如果不加这个参数，即使 `--min-pass-rate 0.0`，只要相对基线有回退，`run_eval.py` 仍会返回 1，违背「永不失败」的设计。加上它，门禁判定才完全交给 `gate_check.py`。

### 6.3 Fork PR 的安全边界

GitHub 的硬规则：**fork 仓库的 PR 拿不到你仓库的 Secrets**。所以：

- `lint-cases` / `smoke-l1` 不依赖 secret，fork PR 也能跑，保证外部贡献者至少过格式门禁；
- `eval-rag` / `eval-agent` 需要 `LLM_API_KEY`，只在 `push` 到 main 或手动 `workflow_dispatch`（且勾选 `run_full_eval`）时触发，fork PR 直接跳过（用 `if:` 条件判断）。

这样既不会把 key 泄露给外部 PR，也不会因为「fork PR 跑不了 L2 评测」而卡住合并。

### 6.4 基线（baseline.json）怎么维护

**两个系统各有一份基线，绝不共用**：`reports/rag/baseline.json` 与 `reports/agent/baseline.json`。原因见 §5.3 的目录约定——用例集、成本、失败域都不同，混用会让基线互相覆盖、通过率被平均、失败无法定位。

基线是门禁的「参照物」，维护规则：

1. **首次（RAG）**：在 main 上跑一次完整 regress 并直接写成基线：

   ```bash
   python run_eval.py --cases datasets/rag_cases.jsonl --mode regress \
     --out reports/rag/report.json \
     --baseline reports/rag/baseline.json \
     --update-baseline
   ```

2. **首次（Agent）**：同理，换用例集与目录：

   ```bash
   python run_eval.py --cases datasets/agent_cases.jsonl --mode regress \
     --out reports/agent/report.json \
     --baseline reports/agent/baseline.json \
     --update-baseline
   ```

   `--update-baseline` 会把本次报告复制成 `--baseline` 指定的路径（不传 `--baseline` 时默认落到报告同目录的 `baseline.json`），然后 `git add` 提交这两份基线；
3. **日常**：CI 只读 baseline，不写 baseline；
4. **升级基线**：当你有意提升了某个系统的能力（比如换了更好的模型），确认新报告整体不差于旧基线后，重跑上面带 `--update-baseline` 的命令覆盖对应系统的基线并提交，commit message 写清「baseline 升级原因」；
5. **禁止**：为了让 CI 变绿而偷偷改 baseline——这等于把门禁关掉。

> 注意 1：baseline 的用例集必须和 CI 跑的用例集**口径一致**。如果 baseline 是 6 条 explore 报告、CI 跑 46 条 regress，diff 会把 40 条当成 `new_cases`，`pass_rate_delta` 失去意义。
>
> 注意 2：`--update-baseline` 的落盘路径跟随 `--baseline`（或 `--out` 所在目录），所以 RAG 与 Agent 各自更新时不会互相覆盖。旧的 `reports/baseline.json`（单文件时代产物）可以删掉。

---

## 7. 提交到仓库后怎么跑

### 7.1 一次性准备：配置 Secrets

进入 GitHub 仓库 → `Settings` → `Secrets and variables` → `Actions` → `New repository secret`，添加：

| Secret 名 | 值 |
| --- | --- |
| `LLM_API_KEY` | 你的 DeepSeek / OpenAI key |
| `LLM_BASE_URL` | 例如 `https://api.deepseek.com` |
| `LLM_MODEL` | 例如 `deepseek-chat` |

> 这些值只存在 GitHub 加密存储里，workflow 里通过 `${{ secrets.LLM_API_KEY }}` 注入，不会出现在日志中。

### 7.2 触发方式

| 触发 | 说明 |
| --- | --- |
| `push` 到 main | 自动跑 `lint-cases` → `smoke-l1` → 并行 `eval-rag` + `eval-agent`（共 4 个 job） |
| 开 PR | 只跑 `lint-cases` + `smoke-l1`（fork PR 拿不到 secret，`eval-rag` / `eval-agent` 被 `if:` 跳过） |
| 手动 `workflow_dispatch` | Actions 页面点 `Run workflow`，勾选 `run_full_eval` 才会跑两个 L2 job |

### 7.3 看结果

1. 打开仓库 `Actions` 标签页，点进最新一次 `AI Eval Platform CI` 运行；
2. 左侧 4 个 job 看哪个红了：`lint-cases` / `smoke-l1` 红 = 用例格式或 gold_chunks 有问题；`eval-rag` / `eval-agent` 红 = 对应系统质量退化；
3. 点 `eval-rag` 或 `eval-agent` → 底部 `Artifacts` 分别下载 `rag-report` / `agent-report`（就是各自的 `report.json`）；
4. 如果门禁失败，`RAG gate check` / `Agent gate check` 那一步的日志会打印 `[FAIL] regressions vs baseline: [...]`，直接告诉你哪个系统、哪几条挂了；
5. 每个 job 的 `Summary` 页还会显示 `pass_rate=xx.xx% (passed/total)`，一眼看水位。

### 7.4 首次推送的推荐顺序

```bash
# 1) 先建两份基线（本地跑，需要全量依赖 + .env）
cd ai-eval-platform
python run_eval.py --cases datasets/rag_cases.jsonl --mode regress \
  --out reports/rag/report.json --baseline reports/rag/baseline.json --update-baseline
python run_eval.py --cases datasets/agent_cases.jsonl --mode regress \
  --out reports/agent/report.json --baseline reports/agent/baseline.json --update-baseline
cd ..

# 2) 提交 workflow + 脚本 + 两份基线
git add .github/workflows/ai-eval.yml \
        ai-eval-platform/requirements-ci.txt \
        ai-eval-platform/scripts/ \
        ai-eval-platform/README.md \
        ai-eval-platform/reports/rag/baseline.json \
        ai-eval-platform/reports/agent/baseline.json
git commit -m "ci: split eval into rag/agent jobs, add per-system baselines"
git push origin main
```

推送后去 Actions 页面确认 `lint-cases` 和 `smoke-l1` 先绿（这两个不花钱），再手动触发一次 `workflow_dispatch` 并勾选 `run_full_eval`，验证 secret 配置与两份基线都正确。

---

## 8. 关键设计决策

| 决策 | 选择 | 理由 |
| --- | --- | --- |
| 评测器组织 | RAG / Agent 分开两个类 | 两者的 `call_system` 和 L1 断言完全不同，合并只会互相污染 |
| 用例集组织 | 分开 `rag_cases.jsonl` / `agent_cases.jsonl` | 依赖不同、跑法不同、成本不同，分开才能独立门禁 |
| L1 判定 | 纯规则（集合命中 / 关键词 / 工具调用） | 确定性、可复现、便宜，作为第一道闸 |
| L2 判定 | deepeval LLM 裁判 | 语义质量只能靠模型判，但贵，所以只在 L1 全绿后才跑 |
| deep 模式聚合 | 取中位数 + 通过率阈值 | 单次采样有噪声，中位数抗离群，通过率容忍偶发波动 |
| 门禁阈值 | 90% + 关键类别 100% | 绝对 100% 必然天天红；90% 是质量水位 |
| 基线对比 | 只报 regressions | 只对「回退」报警，不对绝对分数报警，降噪 |
| 温度 | CI 固定 0 | 消除随机性，保证可复现 |

## 9. 依赖说明

| 文件 | 内容 | 用在哪 |
| --- | --- | --- |
| `requirements.txt` | 全量：torch / faiss / sentence-transformers / deepeval / openai 等 | 本地完整评测、CI 的 `eval-rag` / `eval-agent` job |
| `requirements-ci.txt` | 轻量：deepeval / openai / jieba / rank-bm25 / numpy / pytest | CI 的 `lint-cases` / `smoke-l1` job（不装 torch/faiss） |

> 为什么 CI 要两套依赖：`lint-cases` / `smoke-l1` 只做格式和 gold 查表，装全量 torch/faiss 纯属浪费（几分钟下载 + 几百 MB）。只有 `eval-rag` / `eval-agent` 真正需要跑模型，才装全量。

---

## 10. 一句话总结

> **零成本的先跑、花钱的后跑；阈值门禁而非全绿门禁；只对回退报警而非对分数报警；报告先落地再判定。** 这四条就是「AI 评测接 CI 不退化成噪音」的全部秘密。

