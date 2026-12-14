# MASTER PLAN: Nghiên Cứu Thực Nghiệm & Cải Tiến Năng Lực Agent Của Mid-to-Large Open-Source LLMs

**Phiên bản:** v1.0 (Bản chốt kế hoạch thực thi)  
**Ngày lập:** 07/12/2026  
**Định vị nghiên cứu:** Đánh giá toàn diện năng lực Agent thực chiến của các mô hình Open-Source cỡ trung–lớn (**27B – 120B tham số**, tự host vừa trên **1 GPU 96GB** hoặc **2 GPU 46GB**), đối chiếu trực tiếp với số liệu công bố của Closed Frontier LLMs trên **Terminal-Bench 4.1 & 2.1**, bóc tách điểm gãy cơ chế để phát triển phương pháp cải tiến **không phụ thuộc vào Distillation truyền thống**.

---

## Mục Lục
1. [Bối Cảnh, Động Lực & Chiến Lược Làm Paper](#1-bối-cảnh-động-lực--chiến-lược-làm-paper)
2. [Các Câu Hỏi Nghiên Cứu (Research Questions - RQs)](#2-các-câu-hỏi-nghiên-cứu-research-questions---rqs)
3. [Thiết Kế Benchmark & Giải Pháp Hóa Giải Rủi Ro Ablation](#3-thiết-kế-benchmark--giải-pháp-hóa-giải-rủi-ro-ablation)
4. [Thiết Kế Agent Harness (Cơ Chế Điều Khiển Agent)](#4-thiết-kế-agent-harness-cơ-chế-điều-khiển-agent)
5. [Ma Trận Mô Hình (6 Mid-to-Large OS LLMs) & Quy Hoạch VRAM](#5-ma-trận-mô-hình-6-mid-to-large-os-llms--quy-hoạch-vram)
6. [Quy Trình Chạy Thực Tế Trên Hạ Tầng GPU (SOP Kỹ Thuật)](#6-quy-trình-chạy-thực-tế-trên-hạ-tầng-gpu-sop-kỹ-thuật)
7. [Khung Đo Lường & Phân Tích Lỗi Tự Động (Diagnostic Framework)](#7-khung-đo-lường--phân-tích-lỗi-tự-động-diagnostic-framework)
8. [Cây Quyết Định Từ Kết Quả Empirical Sang Hướng Novelty (Pha 2)](#8-cây-quyết-định-từ-kết-quả-empirical-sang-hướng-novelty-pha-2)
9. [Tiến Độ Thực Hiện Chi Tiết (6 Tuần)](#9-tiến-độ-thực-hiện-chi-tiết-6-tuần)
10. [Checklist Chốt Với Mentor Trước Khi Bấm Máy](#10-checklist-chốt-với-mentor-trước-khi-bấm-máy)

---

## 1. Bối Cảnh, Động Lực & Chiến Lược Làm Paper

### 1.1. Luận điểm cốt lõi (Paper Motivation)
* **Thực tế triển khai:** Các tổ chức và doanh nghiệp muốn triển khai Autonomous Agents (xử lý hệ thống, dữ liệu, vận hành phần mềm, bảo mật) nhưng gặp hai rào cản: (1) không muốn phụ thuộc hoặc gửi dữ liệu nội bộ lên API của Closed Frontier LLMs (OpenAI, Anthropic, Google), và (2) không đủ ngân sách đầu tư cụm máy chủ khổng lồ (8x H100/H200) để host các mô hình mở 400B–671B.
* **Phân khúc chiến lược ("The Self-Hostable Enterprise Sweet Spot"):** Nhóm mô hình mở **27B – 120B tổng tham số** (Dense 27B–70B và Sparse MoE 30B–120B với 3B–17B tham số kích hoạt) là giới hạn tối ưu chạy gọn trên **1 workstation/server 80GB–96GB VRAM duy nhất**.
* **Khoảng trống học thuật:** Phần lớn các bảng xếp hạng hiện nay chỉ báo cáo một con số `Resolution Rate (%)` cuối cùng của các flagship khổng lồ kèm Agent độc quyền của từng hãng. Chúng ta thiếu một **nghiên cứu thực nghiệm có kiểm soát (controlled empirical study)** trả lời rõ: *Khi đặt trong cùng một Agent Harness mở tiêu chuẩn, nhóm OS LLM 27B–120B thua Closed Frontier ở khâu nào trong chu trình nhận thức–hành động dài hạn, và làm sao thu hẹp khoảng cách đó mà không cần chưng cất (distillation) đắt đỏ từ mô hình đóng?*

### 1.2. Chiến lược 2 pha của dự án
* **Pha 1 (Tuần 1–3) — Rigorous Empirical Study:** Đo đạc chuẩn hóa trên **Terminal-Bench 4.1** và **2.1**, lấy trực tiếp số liệu official của Closed LLMs làm mốc tham chiếu (**\$0 chi phí gọi API đóng**), mổ xẻ toàn bộ log thực thi để tìm nguyên nhân gốc rễ.
* **Pha 2 (Tuần 4–6) — Method Innovation (Non-Distillation) & Ablation:** Đánh thẳng vào điểm nghẽn chiếm tỷ trọng lỗi lớn nhất phát hiện ở Pha 1 (ví dụ: *Context Compaction*, *Execution-Grounded Verification/Branching*, *Adaptive Thinking Control*, hoặc *Self-Play Trajectory Preference*), kiểm chứng bằng quy trình Dev/Test tách biệt.

---

## 2. Các Câu Hỏi Nghiên Cứu (Research Questions - RQs)

Toàn bộ Pha 1 được thiết kế xoay quanh **4 câu hỏi nghiên cứu (RQ1–RQ4)** — mỗi RQ sẽ tương ứng với 1 bảng hoặc 1 biểu đồ chính trong bài báo:

* **RQ1 (Frontier Gap & Domain Sensitivity):** Khoảng cách thực tế giữa nhóm OS LLM tầm trung–lớn (27B–120B) và Closed Frontier LLMs trên 7 miền kỹ thuật của Terminal-Bench (*Software, Science, ML, Operations, Security, Hardware, Media*) lớn đến mức nào? Miền nào OS LLM bám sát và miền nào sụp đổ hoàn toàn?
* **RQ2 (Dense vs. Ultra-Sparse MoE & Thinking Trade-offs):**
  * Ở cùng quy mô ~30B–35B, kiến trúc **Ultra-Sparse MoE** (chỉ kích hoạt ~3.3B–3.8B tham số/token) có bị suy giảm khả năng duy trì trạng thái dài hạn so với kiến trúc **Dense** (27B–32B) không?
  * Việc bật suy luận chuỗi dài (`Thinking Mode`) giúp cải thiện tỷ lệ giải bài đến đâu, và ở ngưỡng nào nó gây tác dụng ngược (*over-thinking*, cạn quota token, làm loãng ngữ cảnh)?
* **RQ3 (Harness Coupling & Run-to-Run Stability):**
  * Hiệu năng của OS LLM biến động ra sao khi thay đổi Agent Harness (`terminus-2` vs. `mini-swe-agent`)?
  * Chênh lệch giữa **`Pass@1`** (trung bình 1 lượt), **`Pass@k`** (giải đúng ít nhất 1 trong $k$ lượt — đo *năng lực tiềm ẩn*), và **`Pass^k`** (đúng cả $k/k$ lượt — đo *độ tin cậy sản xuất*) là bao nhiêu?
* **RQ4 (Failure Taxonomy):** Tỷ trọng định lượng của các nhóm nguyên nhân thất bại trong log thực thi là gì, và bao nhiêu phần trăm thất bại đến từ *thiếu tri thức nền* so với *lỗi điều khiển vòng lặp Agent*?

---

## 3. Thiết Kế Benchmark & Giải Pháp Hóa Giải Rủi Ro Ablation

### 3.1. Cơ chế kết hợp "Đôi cánh" `Terminal-Bench 4.1` + `Terminal-Bench 2.1`
Cả hai phiên bản đều chạy trên cùng công cụ **`Harbor`** (`harbor-framework/harbor`), chấm điểm **100% tự động bằng Docker sandbox (Judge-free, \$0 phí API)**, nhưng đóng 2 vai trò bổ trợ hoàn hảo:

| Vai trò trong Paper | Bộ Benchmark | Quy mô & Đặc tính | Mốc Closed / Flagship Tham Chiếu Có Sẵn (`tbench.ai`) |
| :--- | :--- | :--- | :--- |
| **1. Primary Frontier Benchmark (Tập Test Chính & Cuối cùng)** | **Terminal-Bench 4.1** *(bản **63-task CPU-only**)* | - **63 tasks** qua 7 miền (đã lọc bỏ 3 task đòi GPU H100 bên trong Docker để không xung đột VRAM với `vLLM`).<br>- Verifier cứng `RewardKit Worker` chống tuyệt đối reward hacking.<br>- Mỗi task = `1.59%` tổng điểm; sai số chuẩn ở $k=5$ là `~±3.0%`. | - `Copilot Fusion`: **71.2%**<br>- `Claude Opus 5.5 + Claude Code`: **65.8%**<br>- `Gemini 4 Carbon + Antigravity CLI`: **64.5%**<br>- `Claude Sonnet 5.5 + Claude Code`: **63.9%**<br>- `GPT-6.2 Astra + Codex`: **62.1%**<br>- *Flagship mở khổng lồ:* `Qwen4 Max + mini-swe-agent` (**45.2%**), `GLM 5.4` (**44.2%**)<br>- *Mốc mở tầm trung:* `Qwen4-35B-A3B` (**~21.2%**) |
| **2. Controlled Harness Anchor & Dev/Ablation Benchmark** | **Terminal-Bench 2.1** *(bản vá sạch lỗi của 2.0)* | - **89 tasks** (đã sửa ~24 task lỗi Dockerfile/timeout của bản 2.0 gốc).<br>- Dải độ khó trải rộng hơn $\to$ nhóm model 27B–120B đạt từ **15% đến >50%**, độ nhạy rất cao khi test thay đổi nhỏ. | **Chuẩn hóa dưới cùng 1 Agent mở `terminus-2`:**<br>- `GPT-5.3-Codex`: **68.5%**<br>- `Gemini 3.1 Pro`: **65.6% – 70.7%**<br>- `Claude Opus 4.6–4.8`: **62.9% – 66.1%**<br>- `Claude Sonnet`: **51.5% – 58.5%**<br>- `Gemini 3 Flash`: **47.4% – 56.9%** |

### 3.2. Ba quy tắc đảm bảo Ablation Study chắc chắn thành công (Không sợ điểm thấp hay nhiễu)
1. **Chọn đúng Backbone cho Pha Cải tiến & Ablation:** Ở Pha 1 (Empirical), ta báo cáo đủ cả 6 models (kể cả model đạt <10% trên 4.1 để thấy sự phân hóa). Nhưng sang Pha 2 (Cải tiến & Ablation), ta chọn **`Qwen/Qwen4-35B-A3B`** (baseline **~21.2%** trên TB 4.1, tức ~13–14/63 bài đúng) và **`Qwen/Qwen3.8-27B`** làm backbone chính $\to$ nền điểm ~20% rất vững, tốc độ inference cực nhanh, hoàn toàn không bị hiệu ứng chạm sàn (floor effect).
2. **Tách tập Dev / Test nghiêm ngặt:** Tinh chỉnh thuật toán và chạy Ablation chi tiết trên **TB 2.1** (hoặc subset phân tầng 30–40 bài của TB 2.1 nơi tín hiệu rất nhạy), sau đó mang cấu hình đã khóa sang chạy đánh giá độc lập trên **TB 4.1 (63 tasks CPU-only)**. Cách này vừa dễ debug, vừa được Reviewer đánh giá rất cao vì chứng minh **không overfit vào tập test 4.1**.
3. **Chạy lặp nhiều lượt (`-k 3` đến `-k 5`):** Trên 63 bài của TB 4.1, mọi kết quả báo cáo trong bảng chính đều chạy **`-k 5` seeds** (hoặc tối thiểu `-k 3` ở bước sàng lọc) và báo cáo kèm `Mean ± Std / 95% CI` đúng chuẩn bảng xếp hạng `tbench.ai`.

*(Ghi chú mở rộng: Nếu cuối dự án còn dư thời gian và muốn chứng minh phương pháp tổng quát hóa sang cả sửa repo phần mềm lớn, có thể chạy kiểm chứng thêm 1 bảng nhỏ trên **SWE-bench Verified Bash-Only** vì nó dùng chung chính agent `mini-swe-agent`!).*

---

## 4. Thiết Kế Agent Harness (Cơ Chế Điều Khiển Agent)

Sử dụng **2 Agent Harnesses mã nguồn mở có sẵn trực tiếp trong `Harbor`** (không sửa đổi code của chúng ở Pha 1 để đảm bảo tính khách quan tuyệt đối):

1. **`terminus-2` (Agent chính — `-a terminus-2`):**
   * Do chính nhóm tác giả Stanford / Laude Institute của Terminal-Bench thiết kế làm chuẩn trung lập (model-agnostic).
   * Cơ chế: Giao tiếp trực tiếp với phiên `tmux` bền vững trong container, cho phép chạy cả lệnh tương tác (interactive CLI, vim/python REPL, tiến trình chạy nền), không can thiệp thiên vị cho bất kỳ họ model nào.
2. **`mini-swe-agent` (Agent đối chứng — `-a mini-swe-agent`):**
   * Vòng lặp ReAct–Bash siêu tối giản (~100 dòng Python), mỗi lượt sinh 1 khối lệnh bash độc lập.
   * Mục đích: (a) Đo độ nhạy của OS LLM khi chuyển từ interactive `tmux` sang stateless bash calls (RQ3), và (b) So sánh trực tiếp 1:1 với điểm official của `Qwen4 Max + mini-swe-agent` (**45.2%**) trên bảng xếp hạng TB 4.1.

---

## 5. Ma Trận Mô Hình (6 Mid-to-Large OS LLMs) & Quy Hoạch VRAM

### 5.1. Đánh giá 2 lựa chọn phần cứng hiện có
* **Ưu tiên số 1 — Máy `1x NVIDIA 96GB VRAM` (`TP=1`):** Lý tưởng nhất. Toàn bộ model + KV-cache nằm trên 1 GPU duy nhất, loại bỏ 100% nghẽn giao tiếp PCIe giữa 2 card, tốc độ sinh token cao hơn 20%–35%, hỗ trợ phần cứng gốc cho `FP8` và `MXFP4`.
* **Phương án 2 (hoặc chạy song song để nhân đôi tiến độ!) — Máy `2x NVIDIA 46GB VRAM` (~92GB tổng, `TP=2`):** Dùng để chia tải chạy song song các model khác nhau cùng lúc với máy 96GB!
  * *Lưu ý kiểm tra đầu tiên với `nvidia-smi`:* Nếu là **RTX 6000 Ada** $\to$ chạy được cả BF16, FP8, MXFP4, INT4. Nếu là **RTX A6000 (Ampere, sm86)** $\to$ không có nhân FP8 phần cứng, nên chạy **BF16** (cho model 27B–35B) và **AWQ-INT4** (cho model 70B–109B).

### 5.2. Ma trận 6 Models chính thức (Chừa tối thiểu 24GB–35GB VRAM cho KV-Cache 32K–64K)

| Mã | Hugging Face Checkpoint | Kiến trúc (Tổng / Active) | Định dạng chạy (`vLLM`) | VRAM Weights | Lý do khoa học trong thiết kế thí nghiệm |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M1** | `Qwen/Qwen4-35B-A3B` *(hoặc `-FP8`)* | Hybrid MoE (~35B / **3.8B**) | **BF16** (~70GB) hoặc **FP8** (~36GB) | 36–70 GB | **Backbone chủ lực:** Thế hệ mới nhất, baseline ~21.2% trên TB 4.1, tốc độ cực nhanh cho Ablation. |
| **M2** | `Qwen/Qwen3.8-27B` *(hoặc `Qwen/Qwen3-32B`)* | Dense (27B–32B / **27B–32B**) | **BF16** (~54–64GB) | 54–64 GB | **Biến đối chứng Dense & Thinking:** So sánh trực tiếp Dense vs. MoE (M1/M3), và chạy **2 cấu hình: Thinking ON vs. Thinking OFF** (RQ2). |
| **M3** | `Qwen/Qwen3.6-35B-A3B` | Sparse MoE (~35B / **~3B**) | **BF16** (~68GB) | ~68 GB | **Biến đối chứng thế hệ:** Đo bước nhảy năng lực CLI giữa hai thế hệ MoE cùng kích thước (3.6 vs. 4.0). |
| **M4** | `openai/gpt-oss-120b` | Sparse MoE (117B / **5.1B**) | **Native MXFP4** (~61GB) | ~61 GB | Đại diện open-weight lớn nhất của OpenAI (Apache 2.0), kiểm chứng khả năng chuyển giao từ tool-calling sang raw terminal. |
| **M5** | `zai-org/GLM-4.5-Air` | Hybrid MoE (106B / **12B**) | **4-bit AWQ / FP8** (~56–60GB) | 56–60 GB | Đại diện dòng ~100B của Zhipu chuyên tối ưu agentic coding & terminal. |
| **M6** | `meta-llama/Llama-3.3-70B-Instruct` *(hoặc `Llama-4-Scout-17B-16E-Instruct`)* | Dense 70B *(hoặc MoE 109B / 17B)* | **4-bit AWQ** (~40GB / ~58GB) *(hoặc FP8 ~70GB trên 96GB)* | 40–70 GB | Đại diện tiêu chuẩn của hệ sinh thái Meta để đảm bảo tính đa dạng họ mô hình. |

---

## 6. Quy Trình Chạy Thực Tế Trên Hạ Tầng GPU (SOP Kỹ Thuật)

### Bước 1: Chuẩn bị môi trường máy chủ (Linux Host)
1. Kiểm tra phần cứng & ổ đĩa (cần trống **$\ge$ 200 GB** cho cache Hugging Face + Docker layers):
   ```bash
   nvidia-smi
   free -h && lscpu
   df -h
   docker info
   ```
2. Cài đặt `uv`, `vllm` (trong môi trường Python 3.11/3.12 riêng) và `harbor`:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv tool install harbor
   uv venv .venv --python 3.12 && source .venv/bin/activate
   uv pip install -U vllm huggingface_hub
   ```

### Bước 2: Quy tắc cấu hình `vLLM` chống lỗi đứt gánh giữa chừng
* **Context Length (`--max-model-len`):** Đặt tối thiểu **`32768`** (khuyên dùng **`65536`** với các model FP8 / MXFP4 / INT4 hoặc dùng `--kv-cache-dtype fp8` trên card 96GB / Ada). Tuyệt đối không dùng mặc định 8K/16K.
* **Tham số Sampling chuẩn hóa:** Giữ nhất quán `temperature=0.6` (khi bật Thinking) hoặc `temperature=0.2` (khi tắt Thinking) theo khuyến nghị model card của từng hãng để không làm hỏng phân phối sinh token của các model reasoning.
* **Ví dụ lệnh bật Server `vLLM`:**
  ```bash
  # Trên máy 1x 96GB (TP=1):
  vllm serve Qwen/Qwen4-35B-A3B-FP8 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 65536 \
    --port 8000

  # Trên máy 2x 46GB (TP=2):
  vllm serve openai/gpt-oss-120b \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 65536 \
    --port 8000
  ```

### Bước 3: Lệnh chạy `Harbor` & Quản lý độ song song (`--n-concurrent`)
* Mỗi container của Terminal-Bench 4.1 (CPU-only) có thể dùng tới `4 vCPUs` và `16 GB System RAM`.
* **Quy tắc đặt `--n-concurrent` theo System RAM của máy chủ:**
  * Máy **32–64 GB RAM**: `--n-concurrent 2`
  * Máy **128 GB+ RAM**: `--n-concurrent 4`
* **Lệnh chạy chuẩn (lưu đầy đủ thư mục jobs/logs để phân tích):**
  ```bash
  export OPENAI_API_BASE="http://localhost:8000/v1"
  export OPENAI_API_KEY="local-vllm"

  # Kiểm tra chính xác MODEL_ID mà vLLM đang mở:
  curl -s http://localhost:8000/v1/models

  # 1. Smoke test 1 lượt (-k 1) để xác nhận pipeline thông suốt:
  harbor run \
    -d terminal-bench/terminal-bench@4.1.0 \
    -e docker \
    -a terminus-2 \
    -m openai/Qwen/Qwen4-35B-A3B-FP8 \
    --n-concurrent 2 \
    -k 1

  # 2. Chạy chính thức lấy số liệu thống kê (-k 3 hoặc -k 5):
  harbor run \
    -d terminal-bench/terminal-bench@4.1.0 \
    -e docker \
    -a terminus-2 \
    -m openai/Qwen/Qwen4-35B-A3B-FP8 \
    --n-concurrent 4 \
    -k 3

  # 3. Chạy trên tập Dev / Controlled Anchor (Terminal-Bench 2.1):
  harbor run \
    -d terminal-bench/terminal-bench-2-1 \
    -e docker \
    -a terminus-2 \
    -m openai/Qwen/Qwen4-35B-A3B-FP8 \
    --n-concurrent 4 \
    -k 3
  ```
  *(Lưu ý nhỏ: Khi chạy bản 4.1 local trên Docker không gắn `--gpus` cho container, nhớ lọc hoặc bỏ qua 3 task yêu cầu GPU nếu dùng gói full 66 tasks, hoặc chỉ định trực tiếp gói/filter 63 CPU-only tasks của Harbor để 3 task GPU không bị tính nhầm là lỗi môi trường).*

---

## 7. Khung Đo Lường & Phân Tích Lỗi Tự Động (Diagnostic Framework)

Để bài báo vượt lên trên một bảng xếp hạng đơn thuần, ta viết 1 script Python phân tích thư mục `jobs/` do `Harbor` sinh ra, trích xuất **4 bảng dữ liệu cốt lõi**:

1. **Bảng 1 — Năng lực & Độ tin cậy (`Pass@1`, `Pass@k`, `Pass^k`):**
   * `Pass@1`: Xác suất thành công kỳ vọng của 1 lần chạy.
   * `Pass@k` ($k=3$ hoặc $5$): Tỷ lệ bài giải được ít nhất 1 lần trong $k$ lượt $\to$ **Đo trần tri thức sẵn có trong trọng số**.
   * `Pass^k`: Tỷ lệ bài giải đúng cả $k/k$ lượt $\to$ **Đo độ ổn định thực tế**.
   * **Chỉ số Vàng (`Latent Gap = Pass@k - Pass@1`):** Nếu `Pass@5` đạt 38% trong khi `Pass@1` chỉ đạt 21%, nghĩa là model **đã biết cách giải thêm 17% số bài** nhưng thất bại do chọn sai nhánh hành động hoặc thiếu bước tự kiểm tra!
2. **Bảng 2 — Phân rã theo 7 Miền Kỹ thuật & Độ dài Chuỗi hành động (Horizon Decay):**
   * Tỷ lệ thành công theo số lượt tương tác ($1\text{–}10$, $11\text{–}25$, $26+$ turns) và lượng token tích lũy.
3. **Bảng 3 — So sánh Cặp Đối Chứng Kiến Trúc:**
   * `Dense (M2)` vs. `Sparse MoE (M1, M3)`
   * `Thinking ON` vs. `Thinking OFF` (tổng số thinking tokens, số lệnh bash thực thi thực tế, tỷ lệ chạm trần thời gian/context).
   * `terminus-2` vs. `mini-swe-agent`.
4. **Bảng 4 — Phân loại 6 Chế độ Thất bại Tự động (Automated Failure Mode Taxonomy):**
   * **FM1 — Context Pollution / Overflow:** Chạm ngưỡng `max_model_len` hoặc quên yêu cầu đầu bài sau khi in ra log dài hàng chục ngàn dòng (`cat`, compiler logs, stack traces).
   * **FM2 — Stagnation / Action Looping:** Gọi lặp cùng một nhóm lệnh thất bại $\ge 3$ lượt liên tiếp mà không đổi giả thuyết sửa lỗi.
   * **FM3 — Premature Exit (Unverified Completion):** Báo cáo hoàn thành (`task complete`) mà chưa từng chạy lệnh test/kiểm tra kết quả đầu ra, hoặc bỏ sót một phần yêu cầu đề bài.
   * **FM4 — Reasoning Starvation / Over-Thinking:** Đốt >70% thời gian/token vào suy nghĩ nội tâm (`<think>`) nhưng tương tác khám phá môi trường quá ít (<5 lệnh bash) trước khi hết giờ (timeout).
   * **FM5 — Environment / State Corruption:** Chạy lệnh làm hỏng cấu hình container, xóa nhầm file nguồn hoặc treo tiến trình tương tác trong `tmux` (ví dụ kẹt trong `vim`/`less`/interactive prompt không thoát ra được!).
   * **FM6 — Hard Knowledge Deficit:** Thao tác terminal chuẩn, kiểm tra đầy đủ nhưng thiếu kiến thức chuyên sâu về thuật toán/domain (ví dụ viết sai kernel khoa học hoặc giải sai lỗ hổng mật mã).

---

## 8. Cây Quyết Định Từ Kết Quả Empirical Sang Hướng Novelty (Pha 2)

Sau khi có Bảng 1 & Bảng 4 ở cuối Tuần 2–3, bạn và anh Mạnh sẽ **chốt thẳng hướng Novelty (không cần Distillation)** theo cây quyết định thực chứng sau:

| Nếu dữ liệu Empirical chỉ ra... | Hướng Novelty Đề Xuất (Không cần Teacher Distillation) | Cách kiểm chứng & Lý do dễ ra Paper mạnh |
| :--- | :--- | :--- |
| **Kịch bản A:** `FM1 (Context Pollution)` + suy giảm mạnh sau bước thứ 15 chiếm tỷ trọng lỗi lớn (>30%). | **Structured Terminal Context Compaction & Working-State Memory:** Cơ chế tự động thu gọn output thô của terminal (log cài đặt, compile, đọc file dài) thành *Bản ghi Trạng thái Hệ thống cô đọng (Structured State Snapshot)* sau mỗi mốc con, giữ cửa sổ chú ý của OS LLM luôn sạch. | Training-free (hoặc kèm LoRA nhỏ), giảm mạnh cả KV-cache VRAM lẫn lỗi quên ràng buộc, tăng điểm rõ rệt ở các task dài 25+ bước. |
| **Kịch bản B:** Khoảng cách `Pass@5 - Pass@1` rất rộng (>12–15%) + `FM3 (Premature Exit)` và `FM2 (Stagnation)` cao. | **Execution-Grounded Pre-Exit Verifier & Failure-Triggered Rollback/Branching:** Chặn hành vi thoát sớm bằng bước tự sinh *checklist kiểm chứng thực thi* bắt buộc trên bash trước khi đóng task; đồng thời phát hiện vòng lặp lỗi để ép reset giả thuyết từ mốc trạng thái sạch gần nhất. | Biến trực tiếp năng lực tiềm ẩn (`Pass@k`) thành năng lực thực tế (`Pass@1`) với chi phí token tăng rất ít. |
| **Kịch bản C:** Bật `Thinking ON` làm tăng `FM4 (Over-Thinking / Timeout)` ở bước đọc/thăm dò nhưng lại cần thiết ở bước debug khó. | **Event-Driven Adaptive Reasoning Budget:** Tự động tắt Thinking ở các bước thao tác shell/đọc file thường quy, chỉ kích hoạt Deep Thinking khi gặp *State Surprise* (mã thoát lệnh `exit_code != 0` hoặc kết quả test thất bại). | Rất mới cho nhóm Hybrid-Thinking OS Models (`Qwen3/3.8/4`, `GLM-4.5`), vừa tăng tốc độ hoàn thành vừa tránh tràn context. |
| **Kịch bản D:** Muốn có thêm thành phần huấn luyện trọng số (Post-training) nhưng \$0 phí Teacher ngoài. | **On-Policy Self-Contrastive Trajectory Tuning (LoRA/GRPO nhẹ trên model 27B/35B-A3B):** Thu thập chính các cặp trajectory *(Thành công vs. Thất bại trên cùng 1 task từ các lượt chạy `Pass@k`)* trên tập Dev (TB 2.1) để tinh chỉnh LoRA giúp model tránh lặp lại các bẫy `FM2/FM3/FM5`. | Tự cải thiện 100% từ trải nghiệm sandbox của chính OS LLM (Self-Improvement), hoàn toàn độc lập với GPT/Claude! |

*(Mẹo kết hợp: Thường kết hợp **2 mô-đun nhẹ bổ trợ nhau** — ví dụ **Context Compaction + Pre-Exit Execution Verification**, hoặc **Inference Control + Self-Contrastive LoRA** — sẽ tạo thành một Framework hoàn chỉnh, đủ độ dày kỹ thuật cho một bài hội nghị tốt).*

---

## 9. Tiến Độ Thực Hiện Chi Tiết (6 Tuần)

* **Tuần 1 — Setup & Pilot Calibration:**
  * Dựng môi trường `vLLM` + `Harbor` + Docker trên máy GPU (`1x 96GB` và/hoặc `2x 46GB`).
  * Chạy Pilot `-k 1` với `Qwen/Qwen4-35B-A3B` trên cả **TB 4.1 (63 CPU-only)** và **TB 2.1 (89 tasks)** dưới `terminus-2`.
  * Viết xong script Python tự động đọc log `jobs/` của Harbor và trích xuất thống kê sơ bộ.
* **Tuần 2 — Chạy Full Empirical Matrix (6 Models):**
  * Nếu dùng được cả 2 máy (`1x 96GB` + `2x 46GB`), chia đôi danh sách 6 models chạy song song qua đêm: chỉ mất ~4–6 ngày là hoàn tất toàn bộ `-k 3` runs trên `TB 4.1` và `TB 2.1` + cặp đối chứng `Thinking ON/OFF` và `mini-swe-agent`.
* **Tuần 3 — Phân Tích Dữ Liệu Empirical & Chốt Thuật Toán Cải Tiến:**
  * Hoàn thiện bộ bảng/biểu đồ cho **RQ1 – RQ4** (phần này đã xong 50% nội dung bài báo!).
  * Họp với Mentor Mạnh, nhìn vào tỷ trọng lỗi `FM1–FM6` và `Pass@k - Pass@1` để chốt 1 hướng Novelty từ Mục 8.
* **Tuần 4 — Thiết Kế & Tinh Chỉnh Phương Pháp Mới (Trên Tập Dev `TB 2.1`):**
  * Cài đặt phương pháp cải tiến lên backbone `Qwen4-35B-A3B` (và `Qwen3.8-27B`).
  * Lặp nhanh và debug trên tập con của `TB 2.1`.
* **Tuần 5 — Chạy Đánh Giá Cuối & Ablation Đầy Đủ (Trên `TB 4.1` với `-k 5`):**
  * Đóng băng thuật toán, chạy full `-k 5` seeds trên **TB 4.1 (63 CPU-only tasks)** và **TB 2.1**, chạy đủ bảng Ablation tắt từng thành phần + kiểm chứng tính tổng quát trên ít nhất 2 models (1 MoE + 1 Dense).
* **Tuần 6 — Viết Bài & Đóng Gói Mã Nguồn Mở:**
  * Hoàn thiện bản thảo paper: *Phần 1: Empirical Findings (RQ1–RQ4)* $\to$ *Phần 2: Proposed Method & Results/Ablations*, kèm biểu đồ Pareto (Accuracy vs. Token/Latency Cost).

---

## 10. Checklist Chốt Với Mentor Trước Khi Bấm Máy

Bạn có thể dùng đúng 5 gạch đầu dòng này để báo cáo ngắn gọn và chốt với anh Mạnh:
- [x] **Benchmark:** Dùng **Terminal-Bench 4.1 (63 tasks CPU-only)** làm tập đánh giá chuẩn mới nhất (lấy thẳng điểm Closed LLM từ `tbench.ai`), kết hợp **Terminal-Bench 2.1 (89 tasks)** làm tập đối chứng chuẩn hóa dưới cùng `terminus-2` và làm tập Dev cho Ablation.
- [x] **Agent Harness:** Cố định **`terminus-2`** (chính) và **`mini-swe-agent`** (đối chứng) ngay trong framework **`Harbor`** — 100% chấm bằng Docker, tốn **\$0 tiền API ngoài**.
- [x] **Dàn OS Models (27B–120B):** 6 models vừa khít VRAM 92GB–96GB (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `gpt-oss-120b`, `GLM-4.5-Air`, `Llama-3.3-70B / Llama-4-Scout`), thiết kế sẵn cặp đối chứng *Dense vs. MoE* và *Thinking ON vs. OFF*.
- [x] **Hóa giải rủi ro điểm thấp / nhiễu Ablation:** Dùng `Qwen4-35B-A3B` (baseline ~21.2% trên TB 4.1) và `Qwen3.8-27B` làm backbone cải tiến chính, chạy lặp `-k 3` đến `-k 5` lượt.
- [x] **Hướng Novelty (Không dùng Distillation):** Quyết định dựa trên số liệu bóc tách lỗi thực tế sau Tuần 2 (`Latent Gap Pass@k - Pass@1` và 6 nhóm lỗi `FM1–FM6`).
