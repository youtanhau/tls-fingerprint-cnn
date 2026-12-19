#!/usr/bin/env python3
r"""Reproducible academic Word (.docx) draft builder for the TLS 1.3 fingerprinting course report.

Reads real metrics directly from ``runs/comparison_summary.json`` and embeds the 300-DPI
Chinese academic figures from ``reports/figures/`` to produce:
``reports/TLS1.3_加密流量指纹识别课程报告_初稿.docx``

Strictly read-only with respect to existing business code, models, datasets, and run logs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

from convert_to_docx import (
    IMG_LINE_RE,
    ORDERED_LIST_RE,
    BULLET_LIST_RE,
    HEADING_RE,
    TABLE_CAP_RE,
    _is_table_separator,
    add_centered_table_caption,
    add_markdown_three_line_table,
    append_inline_rich_text,
    append_math_to_paragraph,
    clear_paragraph_indent,
    configure_document_styles_and_page,
    set_first_line_two_chars,
    set_run_fonts,
)

SUMMARY_JSON = PROJECT_ROOT / "runs" / "comparison_summary.json"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_OUT_DOCX = PROJECT_ROOT / "reports" / "TLS1.3_加密流量指纹识别课程报告_初稿.docx"
STRICT_TABLE_CAP_RE = re.compile(r"^(?:\*\*)?(表\s*\d+\s{2,}[^。]+?)(?:\*\*)?\s*$")
STRICT_FIG_CAP_RE = re.compile(r"^图\s*\d+\s{2,}[^。]+$")


def add_academic_running_header(doc: Document, header_text: str) -> None:
    """Add a centered 9 pt academic running header with a subtle bottom rule."""
    for section in doc.sections:
        header = section.header
        header.is_linked_to_previous = False
        p = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        clear_paragraph_indent(p)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)

        run = p.add_run(header_text)
        set_run_fonts(
            run,
            cn_font="宋体",
            en_font="Times New Roman",
            size_pt=9.0,
            bold=False,
            color_rgb=(71, 85, 105),
        )

        p_pr = p._p.get_or_add_pPr()
        p_bdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="4" w:space="3" w:color="94A3B8"/>'
            "</w:pBdr>"
        )
        p_pr.append(p_bdr)


def add_code_block(doc: Document, code_lines: list[str]) -> None:
    """Render a fenced code block in a shaded monospace frame that avoids awkward page splits."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    clear_paragraph_indent(p)
    p.paragraph_format.left_indent = Pt(6)
    p.paragraph_format.right_indent = Pt(6)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.keep_together = True

    p_pr = p._p.get_or_add_pPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="F8FAFC"/>')
    bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="12" w:space="6" w:color="1B4965"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>'
        "</w:pBdr>"
    )
    p_pr.append(shd)
    p_pr.append(bdr)

    for idx, line in enumerate(code_lines):
        if idx > 0:
            p.add_run().add_break()
        r = p.add_run(line)
        set_run_fonts(
            r,
            cn_font="宋体",
            en_font="Consolas",
            size_pt=9.0,
            bold=False,
            color_rgb=(15, 23, 42),
        )


def build_report_markdown_source(summary: dict) -> str:
    """Assemble the 8-chapter report Markdown anchored strictly to ``comparison_summary.json``."""
    ds = summary["dataset_info"]
    exp = summary["adaptive_padding_experiment"]
    base = exp["unpadded_baseline"]
    direct = exp["direct_cross_eval_unpadded_on_padded"]
    adapt = exp["adaptive_retrained_padded_on_padded"]
    deltas = exp["comparison_deltas"]

    feat = summary["feature_mode_and_inference_overhead"]
    s1 = feat["signed_len_1ch"]
    s2 = feat["len_iat_2ch"]

    bw = summary["bandwidth_overhead"]
    pc_bw = {row["label"]: row for row in bw["per_class_traffic"]}

    def fmt_prf(d: dict, cls_name: str) -> str:
        c = d["per_class"][cls_name]
        return f"`{c['precision']:.2f}% / {c['recall']:.2f}% / {c['f1']:.2f}%`"

    return rf"""# 基于一维卷积神经网络的 TLS 1.3 加密流量细粒度业务指纹识别与随机填充防御评估

**课程名称**：《高级网络安全》（课程实验报告初稿）

---

## 1. 摘要与关键词

**摘要**：现代传输层安全协议（TLS 1.3）通过对握手扩展、服务端证书及应用层载荷实施全加密，显著提升了网络通信的内容机密性，但加密记录层的帧长序列、传输方向与包间到达时间间隔（IAT）仍构成可被被动窃听者利用的侧信道泄漏面。为定量刻画深度学习流量指纹攻击与随机填充防御之间的攻防博弈关系，本文构建了一套零外部网络依赖的本地可控 HTTPS 靶场与透明旁路记录提取系统，涵盖 6 类具有不同交互状态机特征的加密业务接口（每类采集 `{ds['samples_per_class']}` 条独立流，单集共 `{ds['total_flows_per_archive']:,}` 条），设计并实现了三层多尺度一维卷积神经网络 `TrafficCNN1D`。在固定随机种子 `seed=42` 的分层独立测试集（`N={ds['split_sizes']['test']}`，每类 `27` 条）上的实测结果表明：（1）在无填充条件下，单通道有向对数包长模型（`signed_len`，`{s1['trainable_params']:,}` 参数）测试集准确率与 Macro-F1 均达到 `{base['accuracy']:.2f}%`（95% Clopper-Pearson 二项置信下界为 `97.75%`），引入归一化时间间隔的双通道模型（`len_iat`，`{s2['trainable_params']:,}` 参数）取得统计等价的 `{s2['accuracy']:.2f}%` 准确率（`161/162`），且 CPU 单批（`B=32`）前向推理延迟分别为 `{s1['batch32_ms_mean']:.2f} ms` 与 `{s2['batch32_ms_mean']:.2f} ms`；（2）服务端开启多尺度随机响应填充与随机分片微抖动防御（`--padding`）后，平均单流传输字节由 `{bw['unpadded_mean_flow_bytes']:,.1f} B` 增至 `{bw['padded_mean_flow_bytes']:,.1f} B`（带宽开销 `+{bw['overhead_pct']:.2f}%`），可使未重训静态模型的准确率骤降至 `{direct['accuracy']:.2f}%`（下降 `{deltas['direct_defense_acc_drop_pp']:.2f}` 个百分点）；（3）面对在填充后流量上重新训练的自适应对手，模型准确率回升至 `{adapt['accuracy']:.2f}%`（Macro-F1 `{adapt['macro_f1']:.2f}%`），其中具备多轮客户端出站请求骨架的接口被完全重识别，仅同属单轮 GET 状态机的 `json_probe`（F1 `{adapt['per_class']['json_probe']['f1']:.2f}%`）与 `static_asset`（F1 `{adapt['per_class']['static_asset']['f1']:.2f}%`）因响应体积分布高度重叠而保留显著混淆。本文最后从探针记录定界与网卡 TCP 抓包语义偏差、参数样本比（`190.06:1`）、串行采集时间窗口耦合及 HTTP/2·HTTP/3 多路复用缺失等维度对实验局限性进行了严格批判，并提出基于协议层记录对齐与双向虚设帧的改进方向。

**关键词**：TLS 1.3；加密流量指纹识别；一维卷积神经网络；侧信道分析；随机响应填充；自适应对手评估

---

## 2. 研究背景与威胁模型

### 2.1 TLS 1.3 加密传输的侧信道泄漏面

TLS 1.3（RFC 8446）通过废除静态 RSA 密钥传输、强制临时椭圆曲线迪菲-赫尔曼密钥交换（ECDHE）并将 `ServerHello` 之后的握手消息纳入加密通道，消除了传统深度包检测（DPI）赖以识别业务类型的明文协议字段。即便配合加密客户端问候（ECH）隐藏 `Server Name Indication`（SNI），AEAD 认证加密算法（如 AES-GCM、ChaCha20-Poly1305）的核心安全目标仍是保障**载荷比特的内容不可区分性（IND-CPA / IND-CCA）**，而非掩盖分组传输的时空形态。

当上层 Web API、静态资源、流式事件或远程过程调用（RPC）经由 TLS 记录层封装时，每条外层 `TLSCiphertext` 记录在链路上依然保留 5 字节明文头部（1 字节内容类型 `0x17`、2 字节兼容版本号 `0x0303` 及 2 字节密文长度），从而向链路观察者暴露三类核心元信息：
1. **记录与分组字节长度序列**：AEAD 加密仅引入固定长度的认证标签开销，密文记录长度与上层每次刷新写入的应用层明文块大小保持近似线性映射；
2. **双向传输次序**：客户端至服务端（出站）与服务端至客户端（入站）的帧交替拓扑直接反映了应用层协议是“单轮请求—响应”还是“多轮 Keep-Alive 交互”；
3. **到达时间间隔（IAT）**：服务端分块生成速率、`flush` 刷新节奏与客户端轮间等待时间共同塑造了流量的突发时序轮廓。

### 2.2 受控威胁模型与假设边界

为在严格可控的边界内评估攻防机制，本研究对攻击者位置、观测粒度与先验知识作如下形式化界定：
- **攻击者位置与被动约束**：假设攻击者为位于客户端与目标网关之间的**被动旁路窃听者（Passive On-Path Eavesdropper）**。攻击者不持有任何私钥或会话密钥，不具备解密 TLS 载荷的能力，亦不执行丢包、延迟注入或重放等主动干扰。
- **连接隔离与流重组观测假设**：假设每条样本对应单次完整的 HTTP/1.1 over TLS 连接生命周期，且目标主机同一端口承载 $K=6$ 类候选业务接口（五元组本身不泄露具体接口类别）。特别地，本研究假设攻击者具备**被动 TCP 字节流重组能力**，能够从重组后的双向 TCP 载荷流中解析明文 5 字节 TLS 记录头定界，并对超过以太网最大报文段长度（`1460 B`）的超长记录按 MSS 折算为分组事件序列 $(L, D, \Delta T)$（该假设与真实网卡未重组原始 IP/TCP 抓包的差异详见第 6.1 节批判）。
- **双层级对手能力设定**：
  1. **静态非自适应对手（Static Adversary）**：仅在服务端未开启填充防御阶段采集标注样本训练模型 $\theta_{{\text{{unpad}}}}$，在服务端开启 `--padding` 后直接用旧模型推理，用于评估防御部署初期的即时规避效果；
  2. **强预言机自适应重训对手（Adaptive Retraining Adversary）**：假设目标服务为公开可探测接口，攻击者察觉防御上线后重新向目标接口发起请求，采集与服务端真实填充分布一致的带标签流量集并从头训练新模型 $\theta_{{\text{{adapt}}}}$，用于检验防御机制在分布完全暴露后的残余混淆下界。

---

## 3. 核心原理与系统实现

本研究工程由 5 个核心业务模块构成，整体数据流转与攻防评估闭环如图 1 所示。

![TLS 1.3 加密流量记录层侧信道提取、1D-CNN 分类与随机填充攻防评估流程](reports/figures/fig1_system_pipeline.png)

### 3.1 本地 HTTPS 靶场与旁路记录提取（`collector.py`）

`collector.py` 在本地回环接口 `127.0.0.1` 上构建了“HTTPS 客户端 $\leftrightarrow$ TCP 透明旁路探针 $\leftrightarrow$ 多线程 HTTPS 服务端”的三段式采集架构：
- **证书与加密链路构建**：`ensure_self_signed_cert()` 自动调用 `cryptography`（或回退 `openssl`）在 `certs/` 目录生成并复用 2048 位 RSA 私钥与 SHA-256 自签名证书。客户端加载该证书并启用 `ssl.CERT_REQUIRED` 与主机名校验；每次采集均新建独立 TCP/TLS 连接，在当前 Python 3.14 与 OpenSSL 3 环境下协商标准 TLS 1.3 会话（实测无填充与有填充两套数据集单集 `1,080/1,080`、双集共 `2,160/2,160` 条流的前 9 个握手记录均恒为 `[-517, +127, +6, +28, +851, +286, +74, -6, -74]`，绝对值合计精确为 `1,969 B`）。
- **记录定界与 `1460 B` 等效分段**：针对本地回环 MTU（64 KB）远大于物理以太网帧的问题，透明探针在双向转发套接字上均启用 `TCP_NODELAY`，由 `_segment_tls_wire_bytes()` 解析 TLS 外层 5 字节记录头提取完整密文记录长度 $5 + \text{{rec\_len}}$，再将超过 `ETHERNET_MSS = 1460` 字节的记录切分为 `1460 B` 满载片段与尾部分片，记录出站方向 $d_i = -1$、入站方向 $d_i = +1$ 及 `time.perf_counter()` 相邻事件时间差 $\Delta t_i$。
- **6 类业务画像与随机响应填充机制**：服务端实现了 6 类风格迥异的业务接口，其无填充基准参数与开启 `--padding` 后的随机字节注入、分片刷新参数如表 1 所示。

表 1  6 类加密业务接口的协议交互参数与随机响应填充配置（源自 `collector.py`）

| 类别 ID | 类别标识 (`label_names`) | 请求方式与路径 | 连接与分帧模式 | 无填充基准载荷区间 | 开启 `--padding` 后的附加填充与切片策略 |
| :---: | :--- | :--- | :---: | :--- | :--- |
| `0` | `json_probe` | `GET /api/v1/probe` | 单轮短连接 | 含 `3~10` 个指标的短 JSON（单流均约 `3.0 KB`） | JSON 注入 `3,584~24,576 B` 随机串；按 `2~6` 片随机刷新 |
| `1` | `static_asset` | `GET /static/bundle.js` | 单轮短连接 | 静态脚本主体 `6,144~11,264 B`，整块写出 | 尾部注释附加 `3,072~22,528 B`；按 `2~6` 片随机刷新 |
| `2` | `chunked_stream` | `GET /stream/events` | `chunked` 流 | `6~10` 个 chunk，单块 `280~820 B`，块间停顿 `1.2~2.4 ms` | 每个 chunk 内部独立附加 `512~3,840 B`（保持逐块 flush） |
| `3` | `large_download` | `GET /download/archive.bin` | 单轮短连接 | 二进制块 `32,768~49,152 B`，按 `16 KB` 写出 | 附加 `2,048~18,432 B` 随机字节；按 `2~6` 片随机刷新 |
| `4` | `high_freq_rpc` | `POST /rpc/session` | Keep-Alive `4~6` 轮 | 每轮上传 `96~360 B`（间隔 `0.8~1.8 ms`），响应 `64~240 B` | 每轮响应均附加 `1,536~6,144 B`；单轮超 `1 KB` 时随机切片 |
| `5` | `mixed_multipart` | `POST /content/composite` + `/ack` | Keep-Alive 两阶段 | 上传 `520~1,360 B`；返回头 + 停顿 `1.8~3.2 ms` + `9~15.5 KB` 媒体块 + 确认帧 | 复合段附加 `3,072~18,432 B`、确认段附加 `2,048~12,288 B` 并随机切片 |

从统计干扰原理看，`--padding` 一方面通过大跨度均匀随机字节注入使原本仅约 `3 KB` 的 `json_probe` 膨胀至均值 `17.5 KB`，与 `static_asset`（`24.2 KB`）、`chunked_stream`（`25.5 KB`）及 `high_freq_rpc`（`27.1 KB`）在总字节维度发生大面积重叠；另一方面在 `_write_blocks()` 中对长度超过 `1,024 B` 的响应随机拆分为 `2~6` 次 `wfile.flush()` 写出，并以 `0.45` 的概率在相邻切片间注入 `0.5~1.8 ms` 随机睡眠，从而同时扰动 TLS 记录边界与包间时间间隔。

### 3.2 序列特征表示与无泄漏归一化（`dataset.py`）

`dataset.py` 将变长序列统一截断或右侧补零对齐至固定长度 $L = 128$（实测无填充集最大长度 $L_{{\max}}=49$、有填充集 $L_{{\max}}=64$，故当前数据集中所有样本均完整保留并右侧补零）。记第 $n$ 条流在位置 $t \in \{{1, \dots, 128\}}$ 的字节长度为 $l_{{n,t}} \ge 0$、方向为 $d_{{n,t}} \in \{{+1, -1, 0\}}$（补零位为 $0$）、到达间隔为 $\Delta t_{{n,t}} \ge 0$（秒），定义有向字节量 $x_{{n,t}} = d_{{n,t}} \cdot |l_{{n,t}}|$，构造两类输入张量：
1. **单通道有向对数包长（`signed_len`，$C_{{\text{{in}}}}=1$）**：通过保号对数变换压缩跨越三个数量级的包长动态范围，同时保留正负方向与零填充不动点：
   $$z^{{(0)}}_{{n,t}} = \operatorname{{sign}}(x_{{n,t}}) \cdot \ln\bigl(1 + |x_{{n,t}}|\bigr)$$
2. **双通道长度—时序联合特征（`len_iat`，$C_{{\text{{in}}}}=2$）**：将秒级间隔映射为毫秒对数特征 $\tilde{{\tau}}_{{n,t}} = \ln\bigl(1 + 1000 \cdot \max(\Delta t_{{n,t}}, 0)\bigr)$，并**严格仅在训练集索引 $\mathcal{{I}}_{{\text{{train}}}}$ 的非零有效位置**上计算 95 分位数缩放因子 $s_{{\text{{train}}}}$（在 `runs/unpadded_len_iat/best_model.pt` 中实测拟合值为 $s_{{\text{{train}}}} = 1.2146$），避免验证集与测试集统计信息泄漏：
   $$s_{{\text{{train}}}} = \max\Bigl(\operatorname{{Percentile}}_{{95}}\bigl\{{\tilde{{\tau}}_{{n,t}} \;\big|\; n \in \mathcal{{I}}_{{\text{{train}}}},\, |l_{{n,t}}| > 0\bigr\}},\; 10^{{-3}}\Bigr)$$
   $$z^{{(1)}}_{{n,t}} = \frac{{\tilde{{\tau}}_{{n,t}}}}{{s_{{\text{{train}}}}}} \cdot \mathbb{{I}}\bigl(|l_{{n,t}}| > 0\bigr)$$

### 3.3 多尺度一维卷积分类网络 `TrafficCNN1D`（`model.py`）

`model.py` 构建了包含 3 个卷积下采样块与双路全局池化头的轻量级 1D-CNN。首层采用宽度为 `7` 的一维卷积核捕捉握手切入应用层及多包突发边界，后两层依次收缩至 `5` 和 `3` 提取高层往返语义；末端同时拼接 `AdaptiveMaxPool1d(1)`（提取局部最强满载突发峰值）与 `AdaptiveAvgPool1d(1)`（度量全序列整体负载密度），经 `Dropout(0.3)` 正则化后通过单层线性映射输出 6 维类别 `logits`。网络逐层维度与参数分布如表 2 所示。

表 2  TrafficCNN1D 网络各层算子配置、张量流转与可训练参数明细（源自 `model.py`）

| 网络层级 | 算子结构与超参数 | 输出张量形状 | 参数量（`signed_len` 1ch / `len_iat` 2ch） |
| :--- | :--- | :---: | :---: |
| **Input** | 有向对数包长或双通道序列张量 | $(B, C_{{\text{{in}}}}, 128)$ | `0` |
| **ConvBlock 1** | `Conv1d(C_in, 64, k=7, pad=3, bias=False)` + `BatchNorm1d(64)` + `GELU` + `MaxPool1d(2)` | $(B, 64, 64)$ | `576` / `1,024`（差值 `+448`） |
| **ConvBlock 2** | `Conv1d(64, 128, k=5, pad=2, bias=False)` + `BatchNorm1d(128)` + `GELU` + `MaxPool1d(2)` | $(B, 128, 32)$ | `41,216` |
| **ConvBlock 3** | `Conv1d(128, 256, k=3, pad=1, bias=False)` + `BatchNorm1d(256)` + `GELU` + `MaxPool1d(2)` | $(B, 256, 16)$ | `98,816` |
| **Dual Global Pool** | `Concat[AdaptiveMaxPool1d(1), AdaptiveAvgPool1d(1)]` 并展平为向量 | $(B, 512)$ | `0` |
| **Classifier Head** | `Dropout(p=0.3)` + `Linear(512, 6)` | $(B, 6)$ | `3,078` |
| **总计** | `count_params(model)` | 6 类未归一化 `logits` | **`{s1['trainable_params']:,}`** / **`{s2['trainable_params']:,}`**（`+0.31%`） |

---

## 4. 实验设计与环境配置

### 4.1 数据规模、分层切分与随机种子 `seed=42` 的控制变量说明

正式实验采集无填充基线数据集 `data/unpadded.npz` 与随机填充防御数据集 `data/padded.npz` 各一套。每套包含 `6` 类 $\times$ `180` 条 = `1,080` 条完整 TLS 流。在 `dataset.py` 的 `stratified_split_indices()` 中，按类别严格执行 `70% / 15% / 15%` 分层抽样：
- **训练集（Train）**：`756` 条（每类 `126` 条），用于模型参数更新与 `iat_scale` 拟合；
- **验证集（Validation）**：`162` 条（每类 `27` 条），用于在 `35` 个训练轮次中挑选最优检查点 `best_model.pt`（按最高验证准确率，平局时取更低验证交叉熵损失）；
- **独立测试集（Test）**：`162` 条（每类 `27` 条，完全不参与训练与模型选择），所有最终汇报的分类指标均在该独立测试集上计算。

**关于固定随机种子 `seed=42` 的方法论说明**：全流程在数据采集、分层切分与权重初始化中统一固定默认随机种子 `seed=42`（客户端负载随机源派生为 `seed + 1009`）。从正面控制变量角度，这保证了 `signed_len` 与 `len_iat` 两种特征模式面对完全一致的训练/测试样本划分，且无填充集与有填充集的第 $i$ 条样本具有严格配对的底层业务请求参数；但从统计局限性看，单一固定种子无法度量样本划分方差与模型初始化敏感度（详见第 6.3 节讨论）。

### 4.2 训练超参数、评估口径与实验环境

表 3 汇总了本实验软硬件环境与 `train.py` / `evaluate.py` 的核心超参数设置。需特别说明：由于 `train.py` 保存检查点时未将命令行学习率与批大小字段写入 `.pt` 文件，表 3 中的优化超参数系对照 `train.py` 默认实参及标准执行命令核实，而 `best_epoch`、`best_val_acc` 与 `iat_scale` 系直接读取本地 `runs/*/best_model.pt` 持久化元数据验证所得。

表 3  实验运行环境、模型训练超参数与检查点实测元数据汇总

| 配置项类别 | 参数/指标名称 | 实测配置值或核验结果 | 来源定位 |
| :--- | :--- | :--- | :--- |
| **运行环境** | Python / PyTorch / 计算设备 | Python `3.14.3` / `torch 2.15.0+cpu`（自动回退 `cpu`） | 本地 `.venv` 与 `comparison_summary.json` |
| **序列与切分** | 定长窗口 `seq_len` / 切分比例 | `128` / `756 : 162 : 162`（`70% : 15% : 15%`，`seed=42`） | `dataset.py:167–253` |
| **优化器设置** | 优化算法 / 损失函数 | `AdamW(lr=1e-3, weight_decay=1e-4)` / `CrossEntropyLoss` | `train.py:169–170, 253–255` |
| **学习率调度** | 调度策略 / 训练轮数 / 批大小 | `CosineAnnealingLR(T_max=35, eta_min=5e-5)` / `35` Epochs / `Batch=32` | `train.py:171–173, 253–254` |
| **检查点元数据** | `runs/unpadded` (`signed_len`) | `best_epoch=34`，`best_val_acc=100.00%`，`best_val_loss=0.000786` | 本地 `runs/unpadded/best_model.pt` |
| **检查点元数据** | `runs/unpadded_len_iat` (`len_iat`) | `best_epoch=30`，`best_val_acc=100.00%`，`iat_scale=1.2146` | 本地 `runs/unpadded_len_iat/best_model.pt` |
| **检查点元数据** | `runs/adaptive_padded` (`signed_len`) | `best_epoch=31`，`best_val_acc=90.12%`，`best_val_loss=0.213700` | 本地 `runs/adaptive_padded/best_model.pt` |

`evaluate.py` 基于 $K \times K$ 混淆矩阵 $M = [m_{{i,j}}]$（$m_{{i,j}}$ 为真实类别 $i$ 预测为类别 $j$ 的测试样本计数）计算总体准确率（Accuracy）与宏平均 F1（Macro-F1）：
$$\text{{Accuracy}} = \frac{{\sum_{{c=0}}^{{K-1}} m_{{c,c}}}}{{\sum_{{i=0}}^{{K-1}}\sum_{{j=0}}^{{K-1}} m_{{i,j}}}}, \qquad \text{{Macro-F1}} = \frac{{1}}{{K}}\sum_{{c=0}}^{{K-1}} \frac{{2 P_c R_c}}{{P_c + R_c}}$$
其中第 $c$ 类的精确率 $P_c$ 与召回率 $R_c$ 定义为：
$$P_c = \frac{{m_{{c,c}}}}{{\sum_{{i=0}}^{{K-1}} m_{{i,c}}}}, \qquad R_c = \frac{{m_{{c,c}}}}{{\sum_{{j=0}}^{{K-1}} m_{{c,j}}}}$$
此外，报告与评估表中的平均单流传输字节数（`mean_flow_bytes`）与平均记录/包数统一基于对应 `.npz` 数据集全部 `1,080` 条完整流计算。

---

## 5. 实验结果与消融分析

### 5.1 无填充基线、随机填充防御与自适应重训攻防对比

图 2 与图 3 分别展示了**无填充基线**（`unpadded` 训练 $\to$ `unpadded` 测试）、**随机填充-非自适应直测**（`unpadded` 基线模型直接测试 `padded` 测试集）以及**随机填充-自适应重训**（在 `padded` 训练集上重新训练 35 轮后测试 `padded` 测试集）三种态势下的总体指标、6 类 F1 分化及测试集混淆矩阵分布；完整逐类精确率、召回率与 F1 数据汇总于表 4。

![三种攻防态势下总体分类性能与 6 类接口 F1 分化总览](reports/figures/fig2_attack_defense_overview.png)

![三种攻防态势下独立测试集混淆矩阵对比](reports/figures/fig4_confusion_matrices.png)

表 4  无填充基线、非自适应防御直测与自适应重训在独立测试集（`N=162`，每类 `27` 条）上的表现对比

| 评估维度 / 业务类别 | 无填充基线 (`unpadded→unpadded`) | 随机填充-非自适应 (`unpadded→padded`) | 随机填充-自适应重训 (`padded→padded`) | 自适应重训相对演变分析 |
| :--- | :---: | :---: | :---: | :--- |
| **总体 Accuracy** | **`{base['accuracy']:.2f}%`** (`162/162`) | **`{direct['accuracy']:.2f}%`** (`45/162`) | **`{adapt['accuracy']:.2f}%`** (`140/162`) | 较直测回升 `+{deltas['adaptive_recovery_acc_gain_pp']:.2f} pp`，较基线仍降 `-{deltas['residual_defense_acc_drop_vs_unpadded_pp']:.2f} pp` |
| **总体 Macro-F1** | **`{base['macro_f1']:.2f}%`** | **`{direct['macro_f1']:.2f}%`** | **`{adapt['macro_f1']:.2f}%`** | 较直测回升 `+{deltas['adaptive_recovery_f1_gain_pp']:.2f} pp`，较基线仍降 `-{deltas['residual_defense_f1_drop_vs_unpadded_pp']:.2f} pp` |
| `json_probe` (P / R / F1) | {fmt_prf(base, 'json_probe')} | {fmt_prf(direct, 'json_probe')} | {fmt_prf(adapt, 'json_probe')} | 27 条中 15 条正确、12 条误判为 `static_asset` |
| `static_asset` (P / R / F1) | {fmt_prf(base, 'static_asset')} | {fmt_prf(direct, 'static_asset')} | {fmt_prf(adapt, 'static_asset')} | 27 条中 18 条正确、9 条误判为 `json_probe` |
| `chunked_stream` (P / R / F1) | {fmt_prf(base, 'chunked_stream')} | {fmt_prf(direct, 'chunked_stream')} | {fmt_prf(adapt, 'chunked_stream')} | 26 条正确、仅 1 条误判为 `json_probe` |
| `large_download` (P / R / F1) | {fmt_prf(base, 'large_download')} | {fmt_prf(direct, 'large_download')} | {fmt_prf(adapt, 'large_download')} | 重训后 27/27 完全恢复识别 |
| `high_freq_rpc` (P / R / F1) | {fmt_prf(base, 'high_freq_rpc')} | {fmt_prf(direct, 'high_freq_rpc')} | {fmt_prf(adapt, 'high_freq_rpc')} | 凭多轮负向请求包骨架 27/27 完全恢复 |
| `mixed_multipart` (P / R / F1) | {fmt_prf(base, 'mixed_multipart')} | {fmt_prf(direct, 'mixed_multipart')} | {fmt_prf(adapt, 'mixed_multipart')} | 凭两阶段上传与确认帧结构 27/27 完全恢复 |

注：表内演化差值（如 Macro-F1 的 `+68.15 pp`）系由未舍入原始浮点值求差后再四舍五入，与表内两位小数直接相减可能存在 `±0.01 pp` 差异。

围绕表 4 与图 3 的混淆矩阵转移路径，可以得出三层递进的因果结论：
1. **无填充基线的高可分性与统计置信区间**：在未设防受控靶场中，单通道 `TrafficCNN1D` 实现了 `162/162`（`100.00%`）零误判（见图 3(a) 对角线）。需客观指出，在测试集容量 $N=162$ 下，`162/162` 对应的 95% Clopper-Pearson 精确二项置信区间为 `[97.75%, 100.00%]`（单类 `27/27` 对应 `[87.23%, 100.00%]`），这证明在无背景混叠的单连接条件下，TLS 1.3 记录层长度与方向足以高度暴露业务类别。
2. **非自适应对手为何退化至 `27.78%`**：基线模型高度依赖入站总体积与连续满 MSS 包数划分决策边界。开启 `--padding` 后，短流体积大幅膨胀，如图 3(b) 所示：`json_probe` 有 `13` 条被判为 `static_asset`、`11` 条被判为 `large_download`（召回率 `0.00%`）；`static_asset`（`20/27`）与 `chunked_stream`（`24/27`）大比例越过下载体积阈值涌入 `large_download` 列（致使其精确率跌至 `27.84%`）；而 `high_freq_rpc` 因每轮短响应被填充数 KB，全部 `27` 条样本整体漂移并被误判为 `mixed_multipart`。这表明多尺度随机响应填充能有效击穿静态离线训练的指纹分类器。
3. **自适应重训回升至 `86.42%` 的结构性根源与单向填充盲区**：当对手在有填充流量上重新训练后，网络自动屏蔽了被噪声污染的单响应总体积特征，转而提取未被响应填充掩盖的**协议状态机不变量**：
   - 对于 `high_freq_rpc` 与 `mixed_multipart`（重训 F1 均为 `100.00%`），服务端响应填充完全未改变客户端发出的负向请求记录（$d_{{n,t}}=-1$）次数与相对体积，`4~6` 次串行负向脉冲与“首轮上传 + 尾部确认”的两阶段双向拓扑在卷积特征图上依然一目了然；
   - 对于 `chunked_stream`（重训 F1 `98.11%`），`collector.py` 在开启填充时未对其叠加 `_write_blocks` 跨块合并，仍保留 `6~10` 次逐块刷新及尾部分片特征；`large_download` 填充后均值达 `53,970.6 B`，其连续满 MSS 入站包序列上限仍显著高于其余单轮接口；
   - **唯一保留强防御效果的是同属“单次 GET 请求 + 单次响应关闭”同构状态机的 `json_probe` 与 `static_asset`**：如图 3(c) 左上角 $2 \times 2$ 子块所示，全测试集 `22` 次误判中有 `21` 次发生在这两类之间（`12` 条 `json_probe` 误判为 `static_asset`、`9` 条反向误判），证明当协议交互方向骨架相同时，随机响应填充能够产生不可约减的分布重叠（非零贝叶斯错误率）。

### 5.2 `signed_len` 与 `len_iat` 特征消融及推理开销分析

在 `data/unpadded.npz` 上对单通道 `signed_len` 与双通道 `len_iat` 的分类指标及 CPU 前向推理延迟（预热 `60` 次后连续计时 `400` 次）对照结果如图 4 与表 5 所示（注：仓库未开展 `len_iat` 在 `padded.npz` 上的自适应重训实验，亦未落盘逐轮训练数值日志，故此处严格仅汇报已记录的实测项）。

![单双通道特征消融及 CPU 前向推理延迟对比](reports/figures/fig3_feature_ablation_overhead.png)

表 5  `signed_len` 与 `len_iat` 特征模式的分类指标、参数规模与 CPU 前向推理延迟对照

| 特征模式 | 输入维度 | 可训练参数量 | 最优验证轮次 | 无填充测试 Accuracy | 无填充测试 Macro-F1 | 非自适应直测有填充 Accuracy | 单 Batch (`B=32`) 耗时 | 折合单样本耗时 (`B=32`) | 单样本实时 (`B=1`) 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`signed_len`（1 通道）** | `(B, 1, 128)` | `{s1['trainable_params']:,}` | Epoch `34` | **`{s1['accuracy']:.2f}%`** (`162/162`) | **`{s1['macro_f1']:.2f}%`** | `{s1['direct_on_padded_accuracy']:.2f}%` | `{s1['batch32_ms_mean']:.2f} ± {s1['batch32_ms_std']:.2f} ms` | `{s1['amortized_per_sample_ms']:.3f} ms` | `{s1['single_sample_b1_ms_mean']:.2f} ± {s1['single_sample_b1_ms_std']:.2f} ms` |
| **`len_iat`（2 通道）** | `(B, 2, 128)` | `{s2['trainable_params']:,}` (`+0.31%`) | Epoch `30` | **`{s2['accuracy']:.2f}%`** (`161/162`) | **`{s2['macro_f1']:.2f}%`** | `{s2['direct_on_padded_accuracy']:.2f}%` | `{s2['batch32_ms_mean']:.2f} ± {s2['batch32_ms_std']:.2f} ms` | `{s2['amortized_per_sample_ms']:.3f} ms` | `{s2['single_sample_b1_ms_mean']:.2f} ± {s2['single_sample_b1_ms_std']:.2f} ms` |

实验数据表明：
- **精度统计等价性**：`signed_len`（`162/162`）与 `len_iat`（`161/162`，仅 1 条 `chunked_stream` 误判为 `static_asset`）仅相差 **1 条测试样本**（配对 McNemar 检验 $p=1.00$），二者在无填充测试集上的泛化能力统计等价，不宜过度解读为“时序通道导致泛化退化”；面对同时引入随机分片与微睡眠的 `--padding` 流量时，两种未重训基线模型的准确率均同样降至 `27.78%`。
- **计算开销可忽略**：第二通道仅在首层 `Conv1d(in_ch, 64, k=7)` 增加 `448` 个权重参数（`+0.31%`）。实测 CPU 单 batch 耗时 `{s1['batch32_ms_mean']:.2f} ± {s1['batch32_ms_std']:.2f} ms` 与 `{s2['batch32_ms_mean']:.2f} ± {s2['batch32_ms_std']:.2f} ms` 的微小均值差（`0.25 ms`）远小于单次测量标准差（`~0.7–0.8 ms`），属于宿主机 CPU 调度正常波动（注：该计时针对 `model(xb)` 纯网络前向推理，未包含 `np.log1p` 特征构建耗时）。折合每条流约 `0.19~0.20 ms` 的推理速度具备极高的在线旁路处理吞吐潜力。

### 5.3 随机填充防御的通信带宽开销与安全收益不对称性

图 5 与表 6 汇总了全集 `1,080` 条无填充流与 `1,080` 条有填充流的传输字节及记录/分组数变化（注：表 6 严格采用 `runs/comparison_summary.json` 基于未舍入双精度均值直接求差后四舍五入的权威数值；仓库 `comparison_summary.md` 中 `json_probe` 净增 `+14,509.6 B / +486.67%` 与 `large_download` `+9,965.1 B` 系对已舍入一位小数的均值二次相减所致，相差 `0.1 B / 0.01%`）。

![随机填充防御的分类别传输字节开销与抗重训收益对比](reports/figures/fig5_bandwidth_overhead.png)

表 6  无填充与随机填充防御下各类别平均单流字节数、记录数及自适应重训后残余错误率（源自 `comparison_summary.json`）

| 业务类别 | 无填充均流字节 | 有填充均流字节 | 单流字节净增 | 相对带宽增幅 | 平均记录/包数变化 | 自适应重训后残余错误率 (`100%-F1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0] json_probe` | `{pc_bw['json_probe']['unpadded_avg_bytes']:,.1f} B` | `{pc_bw['json_probe']['padded_avg_bytes']:,.1f} B` | `+{pc_bw['json_probe']['delta_bytes']:,.1f} B` | `+{pc_bw['json_probe']['overhead_pct']:.2f}%` | `{pc_bw['json_probe']['unpadded_avg_pkts']:.1f} → {pc_bw['json_probe']['padded_avg_pkts']:.1f}` | **`{100.0 - adapt['per_class']['json_probe']['f1']:.2f}%`** |
| `[1] static_asset` | `{pc_bw['static_asset']['unpadded_avg_bytes']:,.1f} B` | `{pc_bw['static_asset']['padded_avg_bytes']:,.1f} B` | `+{pc_bw['static_asset']['delta_bytes']:,.1f} B` | `+{pc_bw['static_asset']['overhead_pct']:.2f}%` | `{pc_bw['static_asset']['unpadded_avg_pkts']:.1f} → {pc_bw['static_asset']['padded_avg_pkts']:.1f}` | **`{100.0 - adapt['per_class']['static_asset']['f1']:.2f}%`** |
| `[2] chunked_stream` | `{pc_bw['chunked_stream']['unpadded_avg_bytes']:,.1f} B` | `{pc_bw['chunked_stream']['padded_avg_bytes']:,.1f} B` | `+{pc_bw['chunked_stream']['delta_bytes']:,.1f} B` | `+{pc_bw['chunked_stream']['overhead_pct']:.2f}%` | `{pc_bw['chunked_stream']['unpadded_avg_pkts']:.1f} → {pc_bw['chunked_stream']['padded_avg_pkts']:.1f}` | `{100.0 - adapt['per_class']['chunked_stream']['f1']:.2f}%` |
| `[3] large_download` | `{pc_bw['large_download']['unpadded_avg_bytes']:,.1f} B` | `{pc_bw['large_download']['padded_avg_bytes']:,.1f} B` | `+{pc_bw['large_download']['delta_bytes']:,.1f} B` | `+{pc_bw['large_download']['overhead_pct']:.2f}%` | `{pc_bw['large_download']['unpadded_avg_pkts']:.1f} → {pc_bw['large_download']['padded_avg_pkts']:.1f}` | `{100.0 - adapt['per_class']['large_download']['f1']:.2f}%` |
| `[4] high_freq_rpc` | `{pc_bw['high_freq_rpc']['unpadded_avg_bytes']:,.1f} B` | `{pc_bw['high_freq_rpc']['padded_avg_bytes']:,.1f} B` | `+{pc_bw['high_freq_rpc']['delta_bytes']:,.1f} B` | `+{pc_bw['high_freq_rpc']['overhead_pct']:.2f}%` | `{pc_bw['high_freq_rpc']['unpadded_avg_pkts']:.1f} → {pc_bw['high_freq_rpc']['padded_avg_pkts']:.1f}` | `{100.0 - adapt['per_class']['high_freq_rpc']['f1']:.2f}%` |
| `[5] mixed_multipart` | `{pc_bw['mixed_multipart']['unpadded_avg_bytes']:,.1f} B` | `{pc_bw['mixed_multipart']['padded_avg_bytes']:,.1f} B` | `+{pc_bw['mixed_multipart']['delta_bytes']:,.1f} B` | `+{pc_bw['mixed_multipart']['overhead_pct']:.2f}%` | `{pc_bw['mixed_multipart']['unpadded_avg_pkts']:.1f} → {pc_bw['mixed_multipart']['padded_avg_pkts']:.1f}` | `{100.0 - adapt['per_class']['mixed_multipart']['f1']:.2f}%` |
| **全集总体均值** | **`{bw['unpadded_mean_flow_bytes']:,.1f} B`** | **`{bw['padded_mean_flow_bytes']:,.1f} B`** | **`+{bw['delta_bytes_per_flow']:,.1f} B`** | **`+{bw['overhead_pct']:.2f}%`** | **`26.3 → 38.9`** | **`13.51%` (1-MacroF1)** |

图 5(b) 直观揭示了均匀随机响应填充的**开销—收益错配**：全集总体带宽翻倍（`+101.10%`），其中 `high_freq_rpc` 每流净增字节最高（`+19,928.6 B`，相对增幅 `+278.53%`），但由于未掩护客户端出站请求包，其在自适应对手面前的残余错误率为 `0.00%`（带宽投入完全未转化为抗重训收益）；而真正取得 `42.31%` 与 `36.84%` 残余混淆收益的 `json_probe` 与 `static_asset` 亦付出了 `+486.66%` 与 `+110.27%` 的高昂冗余代价。

---

## 6. 局限性批判与防御建议

站在严格的学术审视角度，当前本地受控仿真实验虽清晰验证了侧信道提取与单向填充的博弈机理，但在特征采集语义、统计泛化能力、采样时序独立性及现代协议生态覆盖上仍存在 4 项核心局限性，必须在解读实验结论时予以明确界定。

### 6.1 旁路探针“先解析 TLS 记录头、再按 1460 B 切分”与真实网卡 TCP 抓包的语义偏差

在 `collector.py` 的 `_segment_tls_wire_bytes()`（第 `395–424` 行）中，探针先解析 5 字节 TLS 外层记录头定界出每一条独立 TLS 记录，再对单条长度超过 `1460 B` 的记录按 `ETHERNET_MSS = 1460` 切片。这一机制与真实物理网卡（`libpcap` / Wireshark）捕获的原始 TCP 报文段存在重要语义差异：TCP 是面向字节流的协议，真实服务端 OpenSSL 在握手阶段会将 `ServerHello (127 B) + CCS (6 B) + EncryptedExtensions (28 B) + Certificate (851 B) + CertificateVerify (286 B) + Finished (74 B)`（合计 `1,372 B < 1,460 B`）合并写入**同一个 TCP 报文段**发送，网卡抓包仅观察到 **1 个 `+1372 B` 的入站 TCP 包**，而本探针将其拆解记录为 **6 个独立的记录层事件**。因此，本文的 `X_len` 严格对应**“完成被动 TCP 流重组后的 TLS 记录层帧长（含超长记录 MSS 等效切片）”**，而非未经重组的网络层 IP 分组；若真实广域网发生跨段粘连、乱序重传且观察者未执行 TCP 流重组，直接套用该特征提取器会产生边界偏移。

### 6.2 合成模板同质性、高参数样本比（单通道 `190.06:1`）与小测试集的“天花板幻觉”

无填充基线取得 `100.00%` 准确率不应被外推为真实公网 TLS 指纹识别的普遍精度，原因在于：
1. **合成业务类内方差受限**：`collector.py` 中 6 类接口由区间不重叠的均匀分布模板生成（如 `json_probe` 恒为数个指标的短 JSON，不存在真实 REST API 从百字节错误码到兆字节分页列表的宽谱跨度）；
2. **高参数样本比与小样本测试分辨率**：`TrafficCNN1D` 拥有 `143,686`（单通道 `signed_len`）至 `144,134`（双通道 `len_iat`）个可训练参数，而训练集仅 `756` 条样本，单通道 `signed_len` 的参数与训练样本比达 **190.06:1**（`143,686 / 756`），双通道 `len_iat` 为 **190.65:1**（`144,134 / 756`）；独立测试集每类仅 `27` 条样本（单样本权重占单类召回率的 `3.70%`、总体准确率的 `0.62%`）；
3. **特征与 `seq_len=128` 的隐式耦合**：由于平均有效记录仅 `26.3~38.9` 步，右侧 `60%~80%` 的补零位经过含可学习偏置 $\beta$ 的 `BatchNorm1d` 后变为非零常数背景并参与 `AdaptiveAvgPool1d(1)` 求均值，使模型权重与固定长度 `128` 强绑定（后续宜改进为基于有效掩码的 `Masked Average Pooling`）。

### 6.3 按类串行整块采集的时间窗口耦合与单一 `seed=42` 的双面性

审查 `collector.py` 第 `707–733` 行采集循环可见两项实验设计局限：
1. **串行整块采集的潜在时间窗口混杂（Temporal Window Confounding）**：采集器按 `class_id = 0..5` 外层循环依次连续采集每类 `180` 条流（每类各占约 `4~6` 秒连续物理时间窗口），而非随机交错采样（Interleaved Sampling）。若宿主机在某一 5 秒窗口内发生后台进程调度抖动，该系统级延迟偏移会集中烙印在单一类别的 `X_iat` 上，而后续在同一 180 条样本内做随机训练/测试切分将共享该时间窗口背景特征；
2. **`seed=42` 复用的双面性与实验矩阵留白**：两次采集均采用默认 `seed=42`，虽实现了无填充流与有填充流底层客户端请求参数的严格一对一配对控制（Eliminating Client-Side Variance），但也降低了跨集测试的独立随机性，且全仓缺少多随机种子（如 5 次不同种子或 5 折交叉验证）的均值±标准差检验；此外，仓库尚未补测双通道 `len_iat` 在 `padded.npz` 上的自适应重训结果，亦未调整 `chunked_stream` 未经 `_write_blocks` 二次合并的防御实现不对称性。

### 6.4 真实公网 TLS 1.3 协议生态缺失项与代码版本锁定细节

与真实生产级互联网流量相比，本地靶场尚未覆盖以下关键协议机制：
- **HTTP/2 多路复用与 HTTP/3（QUIC）并发流交织**：现代浏览器与微服务普遍在单条 TLS 1.3 或 QUIC 连接上通过多 Stream 并发交织传输探测、脚本与流式数据，破坏了本研究“单连接对应单业务标签”的前提；
- **PSK / `0-RTT` 会话恢复与长连接池复用**：真实客户端大量复用连接或通过会话票据省去完整证书交换，不具备实测数据中单集 `1,080/1,080`（无填充与有填充双集共 `2,160/2,160` 条流）完全一致的前 9 条握手记录前缀（绝对值合计 `1,969 B`）；
- **开放世界（Open-World）未知背景流拒识**：当前 6 分类 Softmax 未引入“未知背景类”与置信度拒识阈值，无法衡量海量非目标流量基数下的误报率（FPR）；
- **TLS 1.3 下限未在代码中显式锁定**：`collector.py` 第 `685–691` 行调用 `ssl.PROTOCOL_TLS_SERVER` / `PROTOCOL_TLS_CLIENT` 时未显式配置 `minimum_version = ssl.TLSVersion.TLSv1_3` 及协商版本日志输出，若移植至旧版 OpenSSL 环境存在静默降级至 TLS 1.2 的隐患。

### 6.5 防御参数权衡与协议层演进建议

针对当前单一布尔开关 `--padding` 缺乏多档带宽预算帕累托（Pareto）曲线及无法抵御双向骨架识别的问题，实际防御设计应从“应用层盲目宽幅随机填充”向以下三方面演进：
1. **下沉至协议层原生 $2^k$ 分档桶对齐（Dyadic Record Padding）**：利用 TLS 1.3 原生 `TLSInnerPlaintext` 零字节填充字段（RFC 8446 第 5.4 节）或 HTTP/2 `DATA` 帧 `PADDED` 标志、QUIC `PADDING` 帧，在协议栈底层透明地将记录长度向上取整至离散的 $2^k$ 字节桶（如 `256 B`、`1024 B`、`4096 B`），在无需侵入业务 JSON/JS 代码的前提下以 `15%~30%` 级可控开销消除细粒度包长指纹；
2. **引入双向虚设掩护帧（Bidirectional Dummy Frames）**：针对 `high_freq_rpc` 与 `mixed_multipart` 因客户端出站负向请求脉冲暴露状态机的弱点，需借鉴 WTF-PAD / FRONT 机制在客户端至服务端方向按自适应分布注入加密虚设请求帧（服务端解密后静默丢弃），打破“负向包个数 $\leftrightarrow$ 交互轮数”的确定性映射；
3. **建立“带宽预算—残余准确率”帕累托调优机制**：通过参数化填充倍率（如 `+15%`、`+30%`、`+60%`、`+100%`）评估不同开销档位下的自适应重训准确率，仅对高隐私敏感信令接口分配高掩护预算，避免在低收益通道上浪费带宽。

---

## 7. 总结与后续工作

本文围绕 TLS 1.3 加密流量的记录层侧信道泄漏与随机填充防御博弈开展了系统性的靶场构建、深度学习建模与批判性评估，主要结论如下：
1. **记录层元信息足以支撑高精度毫秒级业务指纹识别**：在受控单连接封闭世界条件下，仅 `14.37 万` 参数的 `TrafficCNN1D` 凭单通道有向对数包长即可在独立测试集上实现 `100.00%` 识别率（CPU 折合单流推理仅需 `0.20 ms`），叠加归一化时间间隔的 `len_iat` 模型在仅增加 `0.31%` 参数的代价下取得了统计等价的分类表现。
2. **单向随机响应填充呈现显著的“抗静态对手强、抗自适应对手分化”特征**：`+101.10%` 带宽开销的多尺度随机响应填充可将未重训静态分类器准确率压制至 `27.78%`（`-72.22 pp`）；但在强预言机自适应重训下总体准确率回升至 `86.42%`，证实纯服务端响应填充仅能有效保护单轮同构请求（使 `json_probe` 与 `static_asset` F1 压制在 `57.69%` 与 `63.16%`），而无法掩盖多轮双向协议的客户端出站骨架。

**后续工作规划**：（1）在现有代码基础上补充随机交错采样（Interleaved Collection）、5 组多随机种子交叉验证、`len_iat` 自适应重训以及多档填充强度帕累托曲线；（2）引入真实公网浏览器抓包数据集与开放世界背景流拒识评估，探索面向 HTTP/2·HTTP/3 多路复用流量的滑动窗口多标签解混叠模型；（3）将本文验证的 1D-CNN 局部时序脉冲提取范式进一步迁移延伸至后量子 TLS（PQC-TLS）混合密钥交换握手识别及密码学实现层面的时间/功耗侧信道神经分析。

---

## 8. 附录：核心代码结构与一键复现说明

本项目完整源代码、数据采集与训练评估脚本、实验对比汇总及图表/报告自动构建脚本均托管于 GitHub 仓库：https://github.com/youtanhau/tls-fingerprint-cnn 。

### 8.1 仓库核心模块职责对照

表 7  项目核心脚本文件与功能职责对照表

| 模块路径 | 代码行数 | 核心功能与输入输出契约 |
| :--- | :---: | :--- |
| `collector.py` | `838` | 本地 `ThreadingHTTPServer` + `ssl` 6 类 HTTPS 接口、自签名证书管理、5B 记录头解析与 `1460 B` 分段、`--padding` 采集输出 `.npz` |
| `dataset.py` | `294` | `.npz` 加载、`seq_len=128` 截断/补零、`signed_len` / `len_iat`（训练集 P95 无泄漏缩放）特征构建、`70/15/15` 分层 `DataLoader` |
| `model.py` | `80` | `TrafficCNN1D` 三层多尺度一维卷积（`k=7,5,3`）+ 双路全局池化（`Max+Avg`）网络定义及 `count_params()` 参数统计 |
| `train.py` | `280` | CUDA/CPU 自动训练循环、`AdamW` + 余弦退火学习率调度、最优验证集检查点 `best_model.pt` 与 `training_curve.png` 保存 |
| `evaluate.py` | `766` | 单集测试与双集攻防对比评估、混淆矩阵绘制、400 次 CPU 推理延迟基准及 `comparison_summary.json/.md` 导出 |
| `scripts/generate_report_figures.py` | `853` | 自动检测中文字体，只读读取真实评估记录与本地检查点，一键生成 `reports/figures/` 下全部 5 幅 300 DPI PNG 图表 |
| `scripts/build_report_docx.py` | `833` | 基于 `comparison_summary.json` 真实指标与 300 DPI 图表自动构建本 Word 课程报告初稿 |

### 8.2 本地完整复现命令流

在项目根目录下激活虚拟环境后，按顺序执行以下命令即可完整复现数据采集、模型训练、攻防评估、300 DPI 图表生成与本 Word 报告构建：

```powershell
# 0. 获取源代码
git clone https://github.com/youtanhau/tls-fingerprint-cnn.git
cd tls-fingerprint-cnn

# 1. 安装依赖（Python 3.10+）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 采集无填充基线与随机填充防御数据集（每类 180 条，共 1,080 条/集）
python collector.py --samples-per-class 180 --out data/unpadded.npz
python collector.py --samples-per-class 180 --padding --out data/padded.npz

# 3. 训练无填充单通道基线、无填充双通道对照及有填充自适应重训模型（35 Epochs）
python train.py --data data/unpadded.npz --epochs 35 --batch-size 32 --lr 1e-3 --feature-mode signed_len --save-dir runs/unpadded
python train.py --data data/unpadded.npz --epochs 35 --batch-size 32 --lr 1e-3 --feature-mode len_iat --save-dir runs/unpadded_len_iat
python train.py --data data/padded.npz --epochs 35 --batch-size 32 --lr 1e-3 --feature-mode signed_len --save-dir runs/adaptive_padded

# 4. 运行非自适应评估与全量自适应+开销对比评估
python evaluate.py --unpadded-data data/unpadded.npz --padded-data data/padded.npz --model runs/unpadded/best_model.pt --save-dir runs/unpadded
python evaluate.py --unpadded-data data/unpadded.npz --padded-data data/padded.npz --unpadded-model runs/unpadded/best_model.pt --padded-model runs/adaptive_padded/best_model.pt --len-iat-model runs/unpadded_len_iat/best_model.pt --save-dir runs/adaptive_padded --summary-dir runs

# 5. 一键生成 300 DPI 高清中文学术图表与本 Word 课程报告初稿
python scripts/generate_report_figures.py
python scripts/build_report_docx.py
```
"""


def build_docx_from_markdown_text(md_text: str, base_dir: Path, docx_path: Path) -> dict[str, int]:
    """Render ``md_text`` (including fenced code blocks, equations, tables, and 300-DPI figures) to ``docx_path``."""
    lines = md_text.splitlines()
    doc = Document()
    configure_document_styles_and_page(doc)
    add_academic_running_header(doc, "TLS 1.3 加密流量侧信道指纹识别与随机填充防御课程报告（初稿）")

    stats: dict[str, int] = {
        "headings": 0,
        "body_paragraphs": 0,
        "list_items": 0,
        "code_blocks": 0,
        "tables": 0,
        "table_captions": 0,
        "figures": 0,
        "display_mathtext_png": 0,
        "inline_omml": 0,
        "inline_mathtext_png": 0,
    }

    fig_counter = 0
    pending_table_caption = False
    in_header_meta = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue
        if re.match(r"^-{3,}\s*$", stripped):
            in_header_meta = False
            i += 1
            continue

        # Fenced code block ```...```
        if stripped.startswith("```"):
            i += 1
            code_buf: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_buf.append(lines[i])
                i += 1
            if i < n:
                i += 1
            add_code_block(doc, code_buf)
            stats["code_blocks"] += 1
            continue

        # Explicit Table Caption line ("表 X  ...")
        tcap_match = STRICT_TABLE_CAP_RE.match(stripped)
        if tcap_match and "|" not in stripped:
            add_centered_table_caption(doc, tcap_match.group(1).strip(), stats)
            pending_table_caption = True
            i += 1
            continue

        # Display equation block $$ ... $$ -> 450-DPI STIX PNG
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2].strip()
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    closing = lines[i].strip()
                    math_lines.append(closing[:-2])
                    i += 1
                expr = "\n".join(math_lines).strip()

            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p)
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.0
            mode = append_math_to_paragraph(p, expr, display=True, font_size_pt=12.0)
            stats[f"display_{mode}"] = stats.get(f"display_{mode}", 0) + 1
            continue

        # Markdown Table block
        if "|" in stripped and (i + 1 < n) and _is_table_separator(lines[i + 1]):
            if not pending_table_caption:
                next_idx = stats.get("tables", 0) + 1
                add_centered_table_caption(doc, f"表 {next_idx}", stats)
            pending_table_caption = False

            tbl_lines = [lines[i], lines[i + 1]]
            i += 2
            while i < n and "|" in lines[i].strip() and lines[i].strip() != "":
                tbl_lines.append(lines[i])
                i += 1
            add_markdown_three_line_table(doc, tbl_lines, stats)
            continue

        # Standalone Image line ![caption](path)
        img_match = IMG_LINE_RE.match(stripped)
        if img_match:
            alt_caption = img_match.group(1).strip()
            rel_img = img_match.group(2).strip()
            img_file = (base_dir / rel_img).resolve()
            if not img_file.exists():
                raise FileNotFoundError(f"Referenced figure not found: {img_file}")

            fig_counter += 1
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p_img)
            p_img.paragraph_format.space_before = Pt(8)
            p_img.paragraph_format.space_after = Pt(2)
            p_img.paragraph_format.line_spacing = 1.0
            p_img.paragraph_format.keep_with_next = True
            run_img = p_img.add_run()
            run_img.add_picture(str(img_file), width=Cm(14.6))

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p_cap)
            p_cap.paragraph_format.space_before = Pt(2)
            p_cap.paragraph_format.space_after = Pt(8)
            p_cap.paragraph_format.line_spacing = 1.15
            cap_label = alt_caption if re.match(r"^图\s*\d+", alt_caption) else f"图 {fig_counter}  {alt_caption}"
            append_inline_rich_text(
                p_cap,
                cap_label,
                cn_font="宋体",
                en_font="Times New Roman",
                size_pt=9.0,
                base_bold=False,
                stats=stats,
            )
            stats["figures"] += 1
            i += 1
            continue

        # Headings
        h_match = HEADING_RE.match(stripped)
        if h_match:
            hashes, title_text = h_match.group(1), h_match.group(2).strip()
            lvl = len(hashes)
            if lvl == 1:
                p_title = doc.add_paragraph()
                p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
                clear_paragraph_indent(p_title)
                p_title.paragraph_format.space_before = Pt(4)
                p_title.paragraph_format.space_after = Pt(10)
                p_title.paragraph_format.line_spacing = 1.25
                p_title.paragraph_format.keep_with_next = True
                append_inline_rich_text(
                    p_title,
                    title_text,
                    cn_font="黑体",
                    en_font="Times New Roman",
                    size_pt=16.0,
                    base_bold=True,
                    stats=stats,
                )
                in_header_meta = True
            else:
                in_header_meta = False
                word_lvl = min(lvl - 1, 3)
                style_name = f"Heading {word_lvl}"
                size_map = {1: 15.0, 2: 13.5, 3: 12.0}
                p_h = doc.add_paragraph(style=style_name)
                p_h.alignment = WD_ALIGN_PARAGRAPH.LEFT
                clear_paragraph_indent(p_h)
                p_h.paragraph_format.keep_with_next = True
                append_inline_rich_text(
                    p_h,
                    title_text,
                    cn_font="黑体",
                    en_font="Times New Roman",
                    size_pt=size_map[word_lvl],
                    base_bold=True,
                    stats=stats,
                )
                stats["headings"] += 1
            i += 1
            continue

        # Ordered or unordered list items
        ol_match = ORDERED_LIST_RE.match(line)
        ul_match = BULLET_LIST_RE.match(line)
        if ol_match or ul_match:
            in_header_meta = False
            if ol_match:
                indent_spaces = len(ol_match.group(1))
                prefix = f"{ol_match.group(2)}. "
                item_body = ol_match.group(3).strip()
            else:
                assert ul_match is not None
                indent_spaces = len(ul_match.group(1))
                prefix = "– " if indent_spaces >= 2 else "• "
                item_body = ul_match.group(2).strip()

            i += 1
            while i < n:
                nxt = lines[i]
                nxt_s = nxt.strip()
                if (
                    not nxt_s
                    or nxt_s.startswith("```")
                    or nxt_s.startswith("$$")
                    or nxt_s.startswith("#")
                    or re.match(r"^-{3,}\s*$", nxt_s)
                    or IMG_LINE_RE.match(nxt_s)
                    or STRICT_TABLE_CAP_RE.match(nxt_s)
                    or ORDERED_LIST_RE.match(nxt)
                    or BULLET_LIST_RE.match(nxt)
                    or ("|" in nxt_s and i + 1 < n and _is_table_separator(lines[i + 1]))
                ):
                    break
                if nxt.startswith("  "):
                    item_body += " " + nxt_s
                    i += 1
                else:
                    break

            p_li = doc.add_paragraph()
            p_li.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_li.paragraph_format.line_spacing = 1.25
            p_li.paragraph_format.space_before = Pt(0)
            p_li.paragraph_format.space_after = Pt(4)
            base_left_pt = 24.0 if indent_spaces >= 2 else 0.0
            p_li.paragraph_format.left_indent = Pt(base_left_pt + 18.0)
            p_li.paragraph_format.first_line_indent = Pt(-18.0)

            run_pfx = p_li.add_run(prefix)
            set_run_fonts(run_pfx, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)
            append_inline_rich_text(
                p_li,
                item_body,
                cn_font="宋体",
                en_font="Times New Roman",
                size_pt=12.0,
                base_bold=False,
                stats=stats,
            )
            stats["list_items"] += 1
            continue

        # Subtitle metadata lines right under Title
        if in_header_meta:
            cleaned_meta = stripped.rstrip("\\").strip()
            p_meta = doc.add_paragraph()
            p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p_meta)
            p_meta.paragraph_format.line_spacing = 1.25
            p_meta.paragraph_format.space_before = Pt(0)
            p_meta.paragraph_format.space_after = Pt(8)
            append_inline_rich_text(
                p_meta,
                cleaned_meta,
                cn_font="宋体",
                en_font="Times New Roman",
                size_pt=11.0,
                base_bold=False,
                stats=stats,
            )
            i += 1
            continue

        # Standard body paragraph
        para_parts = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s.startswith("```")
                or nxt_s.startswith("$$")
                or nxt_s.startswith("#")
                or re.match(r"^-{3,}\s*$", nxt_s)
                or IMG_LINE_RE.match(nxt_s)
                or TABLE_CAP_RE.match(nxt_s)
                or ORDERED_LIST_RE.match(nxt)
                or BULLET_LIST_RE.match(nxt)
                or ("|" in nxt_s and i + 1 < n and _is_table_separator(lines[i + 1]))
            ):
                break
            para_parts.append(nxt_s)
            i += 1

        full_para = " ".join(para_parts)
        p_body = doc.add_paragraph()
        p_body.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_body.paragraph_format.line_spacing = 1.25
        p_body.paragraph_format.space_before = Pt(0)
        p_body.paragraph_format.space_after = Pt(6)
        set_first_line_two_chars(p_body, font_size_pt=12.0)
        append_inline_rich_text(
            p_body,
            full_para,
            cn_font="宋体",
            en_font="Times New Roman",
            size_pt=12.0,
            base_bold=False,
            stats=stats,
        )
        stats["body_paragraphs"] += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    return stats


def audit_draft_docx(docx_path: Path) -> None:
    """Verify chapters, tables, embedded figures, running header/footer, and zero residual markers."""
    doc = Document(str(docx_path))
    h1_titles = [p.text.strip() for p in doc.paragraphs if p.style and p.style.name == "Heading 1"]
    h2_titles = [p.text.strip() for p in doc.paragraphs if p.style and p.style.name == "Heading 2"]
    table_caps = [p.text.strip() for p in doc.paragraphs if STRICT_TABLE_CAP_RE.match(p.text.strip())]
    fig_caps = [p.text.strip() for p in doc.paragraphs if STRICT_FIG_CAP_RE.match(p.text.strip())]
    blips = doc.element.xpath(".//*[local-name()='blip']")

    # Ensure zero raw Markdown / LaTeX markers leaked into visible text
    bad_patterns = [
        ("raw_**", re.compile(r"\*\*")),
        ("raw_##", re.compile(r"(?:^|\s)#{2,}\s")),
        ("raw_dollar", re.compile(r"\$")),
        ("raw_backtick", re.compile(r"`")),
        ("raw_md_img", re.compile(r"!\[[^\]]*\]\(")),
    ]
    leaks: list[str] = []
    for idx, p in enumerate(doc.paragraphs):
        # Skip code block paragraphs (shaded monospace blocks legitimately contain '# 1. 安装依赖' comments)
        is_code = bool(p._p.xpath(".//*[local-name()='shd' and @*[local-name()='fill']='F8FAFC']"))
        for label, pat in bad_patterns:
            if is_code and label in ("raw_##", "raw_backtick"):
                continue
            if pat.search(p.text):
                leaks.append(f"Paragraph[{idx}] ({label}): {p.text[:80]!r}")

    for t_idx, tbl in enumerate(doc.tables):
        for r_idx, row in enumerate(tbl.rows):
            for c_idx, cell in enumerate(row.cells):
                for label, pat in bad_patterns:
                    if pat.search(cell.text):
                        leaks.append(f"Table[{t_idx}]R[{r_idx}]C[{c_idx}] ({label}): {cell.text[:80]!r}")

    print("=" * 76)
    print(f"[Build DOCX] 成功生成课程报告初稿: {docx_path}")
    print(f"  文件大小        : {docx_path.stat().st_size:,} bytes")
    print(f"  一级章节 (共{len(h1_titles)}章) : {h1_titles}")
    print(f"  二级小节数量    : {len(h2_titles)} 节")
    print(f"  原生三线表数量  : {len(doc.tables)} 张 (表题 {len(table_caps)} 个)")
    print(f"  高清实验图数量  : {len(fig_caps)} 幅 (含公式 PNG 总内嵌媒体 {len(blips)} 个)")
    print(f"  语法残留扫描    : {len(leaks)} 处异常")
    if leaks:
        for item in leaks:
            print(f"    ! {item}")
        raise SystemExit(1)
    print("=" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Word course report draft (.docx) from real repository data.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUT_DOCX), help="Output .docx file path.")
    args = parser.parse_args()

    if not SUMMARY_JSON.exists():
        raise FileNotFoundError(f"Missing summary JSON: {SUMMARY_JSON}")

    required_figs = [
        "fig1_system_pipeline.png",
        "fig2_attack_defense_overview.png",
        "fig3_feature_ablation_overhead.png",
        "fig4_confusion_matrices.png",
        "fig5_bandwidth_overhead.png",
    ]
    if not all((FIG_DIR / name).exists() for name in required_figs):
        print("[Build DOCX] 检测到 reports/figures/ 图表未齐备，先自动调用 generate_report_figures.py...")
        import generate_report_figures

        generate_report_figures.main()

    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    md_source = build_report_markdown_source(summary)
    out_docx = Path(args.output).resolve()

    build_docx_from_markdown_text(md_source, PROJECT_ROOT, out_docx)
    audit_draft_docx(out_docx)


if __name__ == "__main__":
    main()
