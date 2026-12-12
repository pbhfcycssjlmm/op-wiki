---
title: "2×Ascend 910C 混合 GDN/MoE 35B-A3B Round 7–8（DP2 vs TP2、r7_best、Full MME、msprof 与 EP=1/F1 门控）"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [launch-bound, comm, memory-bw, os-sched]
model_arch: [moe, vlm]
hardware: "2x Ascend 910C (Atlas A3 Same-Die, DP2xTP1+EP2/EP1 & TP2, HCCS)"
stack: "vLLM-Ascend (Qwen4-35B-A3B A3) + CANN (HDK 25.5.1) + torch_npu"
os_env: "Linux / ARM64 container (cgroup v2, nr_throttled=0)"
workload: "35B-A3B W4A8 混合 GDN/QSA/MoE/mHC VLM；hybrid_v2（c1/c4/decode_tput_v2/mixed_interference_v2/prefill_ttft_v2）、mixed_prod_hybrid（0.5/1.0/2.0 QPS）、Direct Full MME（2,374 题）与 msprof trace"
outcome: success
status: verified
updated: 2026-12-12
tags: [ascend-910c, moe, gdn, mtp, dp2, ep1, fractal-nz, msprof, mme]
sources:
  - cases/2026-12-11-qwen4-35b-a3b-ascend-910c-r6-hybrid-opt.md
---

# 2×Ascend 910C 混合 GDN/MoE 35B-A3B Round 7–8

> [!NOTE]
> 本文沉淀 `2×Ascend 910C`（`Atlas A3` 双 Die 单卡部署口径，HDK `25.5.1`）在 Round 7 完整压榨与 Round 8 Wave 1 实证的结论。全部指标均标注显式基准套件（`hybrid_v2` / `mixed_prod_hybrid` / Direct Full MME）与对照组，不跨版本或跨并发混比。

## L1 问题定义与实测环境

- **延续基线**：承接 [Round 6（D3/D4_final）](2026-12-11-qwen4-35b-a3b-ascend-910c-r6-hybrid-opt.md)，在保证混合 chunked prefill 零异常的前提下，继续压低单并发延迟（`c1_short`/`c1_4k`/`c1_8k` TPOT）、提升多并发吞吐与高并发混推（`mixed_interference_v2`、`prefill_ttft_v2`）稳定性，并完成全量 MME 精度验收。
- **硬件与栈口径**：`2×Ascend 910C`（`DP=2, TP=1, EP=2` 为默认混部主基线；Round 7 Wave 1 复核 `TP=2`；Round 8 Wave 1 实测 `DP=2, TP=1, EP=1`），`MTP=1` 主服（Round 7 复测 `MTP=2/3`），`W4A8/W8A8` 混合量化，`MAX_NUM_BATCHED_TOKENS=2048`。
- **评测套件**：
  - `hybrid_v2`：包含 `c1_short`、`c1_4k`、`c1_8k`、`c4_short`、`decode_tput_v2`（`C=16`）、`mixed_interference_v2`、`prefill_ttft_v2`。
  - `mixed_prod_hybrid`：`0.5 / 1.0 / 2.0 QPS` Poisson 混推生产 SLA 达标率（`TTFT P95` 与吞吐）。
  - **Direct Full MME**：`2,374` 题全量多模态基准（`Perception` + `Cognition`，满分 `2800`）。

## L2 根因定位、优化轨迹与关键数字

### 1. Round 7 Wave 1：`DP2` vs `TP2` 与 `MTP=1/2/3` 并行/投机形态重估（`hybrid_v2` & `mixed_prod_hybrid`）

| 实验配置 | `c1_short` TPOT | `c1_4k` TPOT | `c1_8k` TPOT | `c4_short` (tok/s) | `decode_tput_v2` (tok/s) | `mixed_interference_v2` (tok/s) | `prefill_ttft_v2` | `mixed_prod_hybrid` (`0.5/1.0/2.0 QPS` SLA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R7_DP2_D4`** (`DP2+EP2+MTP1`) | `11.63ms` | `11.41ms` | `11.50ms` | `100.53` | **`272.62`** | **`165.41`** | **`21.49`** (`1238.5ms`) | **`85.3%`** (`TTFT95 2707.4ms`) / `140.77 tok/s (55.9%)` / `165.89 tok/s (17.6%)` |
| `R7_TP2_D4` (`TP2+EP2+MTP1`) | `11.46ms` | `11.18ms` | `11.44ms` | — | `236.73` (`-13.2%`) | `121.21` (`-26.7%`) | `11.41` (`1910.9ms`) | `64.7%` (`4858.1ms`) / `14.7%` / `0.0%` |
| `R7_TP2_MTP2` (`pos1=51.57%`) | `10.77ms` | `10.26ms` | `10.81ms` | — | `209.57` (`-11.5% vs TP2_D4`) | — | — | — |
| `R7_DP2_MTP2` | `10.32ms` | `10.08ms` | `10.42ms` | `113.50` | Rank 0 `507014` 崩溃 | — | — | — |
| `R7_TP2_MTP3` (`pos2=16.6-16.9%`) | `10.28ms` | `9.53ms` | — | — | `254.87` | — | TTFT `+11.5%` | — |

- **并行/投机定案**：`TP=2` 虽然单并发 TPOT 微降 ~0.2ms，但在 `decode_tput_v2 (-13.2%)`、`mixed_interference_v2 (-26.7%)` 与 `prefill_ttft_v2`（`21.49 -> 11.41`，TTFT `1910.9ms`）全面落后，`2.0 QPS` SLA 跌至 `0.0%`；`MTP=2` 在 `DP=2` 下高并发 `decode_tput_v2 (C=16)` 触发 Rank 0 `507014` AI Core 超时；`MTP=3` 二阶接受率仅 `16.6%–16.9%`（`MTP_LOW_POS_ACCEPT`）且拖慢 TTFT `+11.5%`。因此混部继续锁定 **`DP=2 + MTP=1`**。

### 2. Round 7 Wave 2：单变量宿主/投机微优化与 `r7_best` 叠加（对照组 `R7_DP2_ANCHOR_S2`）

同一 `hybrid_v2` 口径下，对照 `R7_DP2_ANCHOR_S2`（`decode_tput_v2 281.57`、`mixed_interference_v2 164.55`、`prefill_ttft_v2 18.86`）：
- **`A2_batch_memcpy`**（批量 D2D/H2D 元数据拷贝）：`decode_tput_v2 281.13`、`mixed 176.33`（**`+7.16%`**）、`prefill_ttft_v2 22.51`（**`+19.35%`**，TTFT `1077.9ms`）。
- **`A3_fuse_mtp_qsa`**（`F3`：MTP QSA 融合）：`c1 11.39/11.37/11.41ms`、`mixed 179.94`（**`+9.35%`**，`ITL P99 207.9ms`）、`prefill 22.31`（**`+18.29%`**）。
- **`A6_gdn_meta_reuse`**（GDN 推理元数据复用）：`decode_tput_v2 284.45`、`mixed 170.03`、`prefill 22.72`（**`+20.47%`**），`c1_4k TTFT 393.4ms`。
- **叠加配置 `R7_DP2_STACK_CORE`（代码配置名 `r7_best`）**：
  - `c1_short`：`40.86 tok/s` / TTFT `227.7ms` / TPOT `11.39ms`
  - `c1_4k`：`38.81 tok/s` / TTFT `397.5ms` / TPOT `11.38ms`
  - `c1_8k`：`29.13 tok/s` / TTFT `747.2ms` / TPOT `11.41ms`
  - `c4_short`：`102.86 tok/s` / TTFT `285.4ms` / TPOT `13.89ms`
  - `decode_tput_v2`：**`294.69 tok/s`**（**`+4.66%` vs `S2 281.57`**） / TTFT `436.3ms` / TPOT `18.24ms`
  - `mixed_interference_v2`：**`183.11 tok/s`**（**`+11.28%` vs `S2 164.55`**） / `ITL P99 213.6ms`
  - `prefill_ttft_v2`：**`22.96 tok/s`**（**`+21.74%` vs `S2 18.86`**） / TTFT `971.2ms`
  - `mixed_prod_hybrid`：`0.5 QPS 88.2% (TTFT95 2863ms)`、`1.0 QPS 141.34 tok/s (TTFT95 2445.4ms, 55.9%)`、`2.0 QPS 167.82 tok/s (20.6%)`
  - **Direct Full MME（2,374 题）**：总分 **`2169.8545 / 2800`**（`Perception 1518.0688`，`Cognition 651.7857`，`macro_mean_acc 84.7013%`，较 `B0 2144.09` **`+1.20%`**，`0` 报错，远满足掉点 `<3%` 红线）。

### 3. `msprof` 瓶颈画像（`R7_CHAMP_CORE`）

- **`C=16` 高并发**：Compute 占比 `80.88% / 82.12%`，`MegaMoe`（CANN MegaMoe 融合算子）占 **`49.94% / 48.29%`**。
- **`C=1` 单并发**：Compute 占比 `90.42% / 92.99%`，其中 `MegaMoe` 占 `45.73% / 48.62%`（MTP 单层耗时 `525.3 us`，BF16 `FLOAT`），`SuperKernel` 占 `20.94% / 19.65%`，`MatMulV2` 占 `14.28% / 13.73%`（`aicM2=0.81`）。
- **`MatMulV2` Top 热点**：`"2,2048;12288,2048"` 累计 **`1579.48ms`**（对应 GDN `in_proj_qkvz`），`"2,4096;2048,4096"` 累计 **`867.65ms`**（对应 `out_proj` / `o_proj`）。

### 4. Round 8 Wave 1 实证（`hybrid_v2`，全链路 `0` errors）

| 实验配置 | `c1_short` TPOT | `c1_4k` TPOT | `c1_8k` TPOT | `c4_short` | `decode_tput_v2` | `mixed_interference_v2` | `prefill_ttft_v2` | `mixed_prod_hybrid` / 显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `R8_ANCHOR_S2` (`r7_best`) | `11.57ms` | `11.52ms` | `11.54ms` | `104.08` | `274.51` (`19.71ms`) | `183.38` (`ITL99 219.9ms`) | `22.30` | 同 `R7_DP2_STACK_CORE` |
| `R8_ANCHOR_S3` (`r7_best`) | `11.49ms` | `11.41ms` | `11.44ms` | `100.77` | `278.08` (`19.52ms`) | `172.23` (`ITL99 217.3ms`) | `18.58` | 同 `R7_DP2_STACK_CORE` |
| **`R8_EP1_R7BEST`** (`EP=1, MC2=0`) | **`10.38ms`** (`44.89 tok/s`, TTFT `205.6ms`) | **`10.18ms`** (`42.65 tok/s`, TTFT `405.2ms`) | **`10.40ms`** (`30.72 tok/s`, TTFT `762.6ms`) | **`105.70`** | `278.53` (`ITL99 210.4ms`) | `170.94` | `18.35` | `0.5 QPS 88.2%` (`TTFT95 2469.7ms`)；单 Die 权重 `18.37 GiB` + KV `34.45 GiB` |
| **`R8_F1_GATED`** (`F1<=64 + FRACTAL_NZ`) | `11.21ms` | `11.08ms` | `11.35ms` | `105.38` | **`279.97`** (`19.14ms`) | `180.84` (`ITL99 209.3ms`) | `20.92` | 消除了 `F1<=512` 的 `prefill_ttft_v2 -9.80%` 回退主矛盾 |

- **`EP=1` vs `EP=2` 架构权衡**：关闭跨卡专家并行（`ENABLE_EXPERT_PARALLEL=0, MC2=0`）消除跨 Die All-to-All 通信后，单并发延迟从 ~`11.5ms` 直接降至 **`10.18–10.40ms`**，`0.5 QPS` SLA 与 `r7_best` 持平（`88.2%` 且 `TTFT95` 降至 `2469.7ms`），同时单 Die 保留 `34.45 GiB` 可用 KV Cache；但在多并发高混推下 `mixed_interference_v2 (170.94)` 不及 `R8_ANCHOR_S2 (183.38)`。
- **Round 8 Wave 2 待测假设（仅登记线索，默认关闭）**：代码仓库已落地 opt-in 开关但尚未完成在线实机评测——大矩阵 `W8A8`（`gdn_qkvz` / `all_big`）与 MTP 单层专家 `W8A8`（以消除 BF16 `MatMulV2` 与 MTP `FLOAT` 算子带宽瓶颈）。

## L3 实操结论与可复用建议

1. **混部默认基线切换至 `r7_best`**：在 `2×Ascend 910C` 混部部署中，保持 `DP=2, TP=1, EP=2, MTP=1, MAX_NUM_BATCHED_TOKENS=2048`，叠加 `A2_batch_memcpy + A3_fuse_mtp_qsa + A6_gdn_meta_reuse`（即 `r7_best`），相较 `ANCHOR_S2` 可在不损精度（Full MME `+1.20%`）的前提下提升 `decode_tput_v2 +4.66%`、`mixed_interference_v2 +11.28%`、`prefill_ttft_v2 +21.74%`。
2. **低并发延迟极客档可用 `EP=1`**：若业务以极低并发延迟敏感为主（`c1 TPOT <= 10.4ms`、`<=0.5 QPS`），可切至 `ENABLE_EXPERT_PARALLEL=0, MC2=0`，节省跨卡 MoE 通信并获得 `34.45 GiB/Die` 充裕 KV 空间。
3. **小批量融合（`F1`）必须门控 token 上限 + `FRACTAL_NZ`**：`F1` 在 `<=64 tokens` 下可加速小并发与 `C=16` 解码（`decode_tput_v2 279.97`, `ITL99 209.3ms`），严禁无上限或过宽阈值（`<=512`）放行到 chunked prefill。

## L4 负结果（不生效/反降与禁忌）

1. **`fastokens` Tokenizer 加速（`A1_fastokens`）**
   - **配置/假设**：启用 `VLLM_USE_FASTOKENS=1`（`fastokens==0.3.5`）替代原生 `tiktoken` 以加速长文本分词/反分词。
   - **实测表现**：静默回退至 `tiktoken`，端到端无增益（原生 `tiktoken` 10K encode 仅 `2.41ms`、decode `0.0028 ms/tok`，CPU tokenizer 并非热点）。
   - **失败/无增益原因**：Qwen4 `tiktoken.model` 含 3-piece BPE 分解规则，`fastokens==0.3.5` 加载报错并被保护分支静默降级。
   - **结论**：**禁用 / 勿投入**，不要将长文本瓶颈归因于 Python tokenizer。
2. **GDN 单算子进一步融合（`A5_fuse_gdn`）**
   - **配置/假设**：在现有图融合基础上启用额外 GDN 融合路径。
   - **实测表现**：`decode_tput_v2` 降至 `269.52 tok/s`（对照基线 `-4.28%`）。
   - **失败/无增益原因**：打断了原有 `SuperKernel`/调度边界，反而引入额外内存搬运或核启动开销。
   - **结论**：**禁用（负优化）**。
3. **`TP=2 + FlashComm1`（`A7a_tp2_flashcomm1`）与 `TP=2 + HCCL AICPU`（`A7b_tp2_hccl_aicpu`）**
   - **配置/假设**：尝试通过 FlashComm1 或切换 HCCL AICPU 挽回 `TP=2` 通信损耗。
   - **实测表现**：`A7a_tp2_flashcomm1` 导致 MTP `tok/chunk` 从 `1.83` 暴跌至 `1.25`（`-33.8%`），`decode_tput_v2` 跌至 `160.87 tok/s`；`A7b_tp2_hccl_aicpu` 令 TPOT 恶化 `+5%`。
   - **失败/无增益原因**：`FlashComm1` 破坏小 batch MTP 验证路径的张量连续性与通信调度；AICPU 通信延迟高于片上调度通道。
   - **结论**：**严禁用于 Qwen4-35B-A3B `TP=2` MTP 场景**。
4. **无合理上限的 `F1` 融合（`F1 <= 512`，`STACK_FULL`）**
   - **配置/假设**：将 `F1` 融合算子放宽至 `<=512 tokens` 并叠入 `r7_best`。
   - **实测表现**：虽使 `c1` 微降至 `11.10/11.06/11.31ms`、`c4 106.65`，但 `prefill_ttft_v2` 从 `22.96` 退化至 `20.71`（**`-9.80%`**）。
   - **失败/无增益原因**：`F1` 算子在大 token chunk（65–512）场景缺少高算力密度 tiling/format 适配，抢占 prefill chunk 算力预算。
   - **结论**：**严格限制 `F1 <= 64 tokens` 并配合 `FRACTAL_NZ`**（如 `R8_F1_GATED`），禁止放大阈值到 prefill 区间。
