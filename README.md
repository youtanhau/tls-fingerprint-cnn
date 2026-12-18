# 基于 1D-CNN 的 TLS 加密流量指纹识别与随机填充防御对比实验

本项目在纯本地回环环境（`127.0.0.1`）下完整构建 **TLS 加密流量细粒度业务指纹识别（Traffic Fingerprinting）** 与 **随机长度响应填充防御（Random Response Padding Defense）** 的攻防对比实验平台，全程无外部网络或底层网卡抓包驱动依赖，支持非自适应防御评估、自适应重训攻击对比、单/双通道特征与推理延迟基准测量及学术报告一键导出。

---

## 一、项目目录结构与模块职责

```text
tls_fingerprint_cnn/
├── collector.py                  # 本地 HTTPS 靶场、自签名证书管理、TCP/TLS 透明旁路探针与 --padding 填充防御采集
├── dataset.py                    # .npz 读取、seq_len=128 定长截断/补零、signed_len / len_iat 特征工程与 70/15/15 分层切分
├── model.py                      # TrafficCNN1D 三层一维卷积 + 双路全局池化分类网络与 count_params() 参数统计
├── train.py                      # 自动选择 CUDA/CPU 训练循环、余弦退火学习率调度、最优权重保存与训练曲线绘制
├── evaluate.py                   # 单集评估、无填充/有填充/自适应重训攻防对比、混淆矩阵绘制及推理/带宽开销汇总导出
├── convert_to_docx.py            # 将 Markdown 学术报告无损转换为原生三线表 + 450 DPI 公式排版的 Word (.docx) 文档
├── requirements.txt              # Python 运行与报告转换依赖声明
├── .gitignore                    # Git 版本控制忽略规则（过滤虚拟环境、证书私钥、缓存及大型二进制权重/数据）
├── report_tls_fingerprint.md     # 《高级网络安全》课程实验完整学术报告（Markdown 源码）
├── report_tls_fingerprint.docx   # 《高级网络安全》课程实验完整学术报告（Word 排版成品）
├── certs/                        # 自动生成并复用的本地 RSA-2048 自签名证书 (server.crt / server.key，已被 git 忽略)
├── data/                         # 采集生成的压缩流量序列数据集 (unpadded.npz / padded.npz)
├── docs/
│   └── review_critique.md        # 答辩前只读审查报告（证据核对、分级质疑点与 12 题高频 Q&A）
├── scripts/
│   ├── generate_report_figures.py # 自动检测中文字体，一键批量生成 300 DPI 高清图表至 reports/figures/
│   └── build_report_docx.py      # 基于真实汇总数据与高清图自动构建 Word 课程报告初稿
├── reports/
│   ├── figures/                  # 批量生成的 300 DPI 中文学术 PNG 图表
│   └── TLS1.3_加密流量指纹识别课程报告_初稿.docx  # 含局限性批判与高清图表的 Word 课程报告初稿
└── runs/                         # 训练与评估实验产物
    ├── unpadded/                 # 无填充基线模型 (signed_len)：best_model.pt、training_curve.png、confusion_matrix.png
    ├── unpadded_len_iat/         # 无填充双通道模型 (len_iat)：best_model.pt、training_curve.png、confusion_matrix.png
    ├── adaptive_padded/          # 有填充自适应重训模型：best_model.pt、training_curve.png、confusion_matrix.png
    ├── comparison_summary.json   # 攻防对比、双特征推理延迟与分类别带宽开销结构化汇总数据
    └── comparison_summary.md     # 可直接复用的实验核心指标对照汇总表
```

### 6 类本地 HTTPS 业务流量画像

| 类别 ID | 标签名称 (`label_names`) | 接口路径 | 连接与传输特征 |
| :---: | :--- | :--- | :--- |
| `0` | `json_probe` | `GET /api/v1/probe` | 单轮短连接轻量 JSON 状态探测，短序列小包响应 |
| `1` | `static_asset` | `GET /static/bundle.js` | 单轮短连接中等体积静态资源（`6~11 KB`）整块下发 |
| `2` | `chunked_stream` | `GET /stream/events` | `Transfer-Encoding: chunked` 分 `6~10` 段流式推送，具明显段间刷新间隔 |
| `3` | `large_download` | `GET /download/archive.bin` | 大体积二进制归档下载（`32~48 KB`），产生长串连续满 MSS（`1460 B`）入站包 |
| `4` | `high_freq_rpc` | `POST /rpc/session` | 单条 TLS 连接内 HTTP/1.1 Keep-Alive `4~6` 轮串行短交互，进出方向交替 |
| `5` | `mixed_multipart` | `POST /content/composite` + `/content/ack` | Keep-Alive 两阶段请求上传 + 分段复合响应 + 尾部确认帧 |

---

## 二、环境安装

兼容 Python `3.10+`，无独立显卡亦可直接使用 CPU 快速完成全部采集、训练与评估：

```powershell
cd tls_fingerprint_cnn

# 1. 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS 终端请使用：
# python3 -m venv .venv && source .venv/bin/activate

# 2. 安装项目依赖
pip install -r requirements.txt
```

---

## 三、完整实验运行命令（从采集到对比评估）

### 1. 数据采集（无填充基线 vs. 随机响应填充防御）

首次运行 `collector.py` 会自动调用 `cryptography`（或系统 `openssl`）在 `certs/` 下生成自签名证书，后续采集自动复用：

```powershell
# 采集无填充基线数据集（每类 180 条 × 6 类 = 1,080 条 TLS 流）
python collector.py --samples-per-class 180 --out data/unpadded.npz

# 采集开启 --padding 随机响应填充防御后的数据集（1,080 条 TLS 流）
python collector.py --samples-per-class 180 --padding --out data/padded.npz
```

可选校验序列预处理、分层切分（`756 / 162 / 162`）与网络参数量：

```powershell
python dataset.py --data data/unpadded.npz --feature-mode signed_len --batch-size 32
python dataset.py --data data/unpadded.npz --feature-mode len_iat --batch-size 32
python model.py
```

---

### 2. 无填充基线训练（单通道 `signed_len` 与双通道 `len_iat`）

```powershell
# (A) 单通道有向对数包长基线模型（保存至 runs/unpadded）
python train.py --data data/unpadded.npz --epochs 35 --batch-size 32 --lr 1e-3 --feature-mode signed_len --save-dir runs/unpadded

# (B) 双通道（包长 + 归一化包间间隔）对照模型（保存至 runs/unpadded_len_iat）
python train.py --data data/unpadded.npz --epochs 35 --batch-size 32 --lr 1e-3 --feature-mode len_iat --save-dir runs/unpadded_len_iat
```

---

### 3. 自适应重训实验（攻击者在随机填充数据上重新训练模型）

```powershell
python train.py --data data/padded.npz --epochs 35 --batch-size 32 --lr 1e-3 --feature-mode signed_len --save-dir runs/adaptive_padded
```

---

### 4. 模型评估与攻防/开销综合对比

```powershell
# (A) 单数据集测试评估（以 len_iat 双通道模型为例）
python evaluate.py --data data/unpadded.npz --model runs/unpadded_len_iat/best_model.pt --save-dir runs/unpadded_len_iat

# (B) 非自适应防御评估（无填充基线模型直接面对开启随机填充的流量，生成对比混淆矩阵至 runs/unpadded/confusion_matrix.png）
python evaluate.py `
  --unpadded-data data/unpadded.npz `
  --padded-data data/padded.npz `
  --model runs/unpadded/best_model.pt `
  --save-dir runs/unpadded

# (C) 自适应重训 + 双特征推理延迟 + 通信带宽开销全量对比（自动导出 runs/comparison_summary.json 与 .md）
python evaluate.py `
  --unpadded-data data/unpadded.npz `
  --padded-data data/padded.npz `
  --unpadded-model runs/unpadded/best_model.pt `
  --padded-model runs/adaptive_padded/best_model.pt `
  --len-iat-model runs/unpadded_len_iat/best_model.pt `
  --save-dir runs/adaptive_padded `
  --summary-dir runs
```

---

## 四、高清图表与课程报告初稿复现

基于已有的真实评估汇总（`runs/comparison_summary.json`）与本地检查点/测试集，可通过以下两条只读脚本重新生成全部 300 DPI 中文学术图表与 Word 课程报告初稿（不触发任何模型重训或业务代码改动）：

```powershell
# 1. 批量生成 300 DPI 高清中文图表（输出至 reports/figures/）
python scripts/generate_report_figures.py

# 2. 生成 Word 课程报告初稿（输出至 reports/TLS1.3_加密流量指纹识别课程报告_初稿.docx）
python scripts/build_report_docx.py
```

**预期输出路径**：
- `reports/figures/`：`fig1_system_pipeline.png`、`fig2_attack_defense_overview.png`、`fig3_feature_ablation_overhead.png`、`fig4_confusion_matrices.png`（本地存在 `.npz`/`.pt` 时生成，否则自动打印缺失提示并跳过）、`fig5_bandwidth_overhead.png`
- `reports/TLS1.3_加密流量指纹识别课程报告_初稿.docx`


