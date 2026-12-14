# Runbook Thực Nghiệm: Chạy Empirical Study Với Terminal-Bench (4.1 & 2.1) Trên Cụm GPU 92GB–96GB VRAM

**Ngày cập nhật:** 07/12/2026  
**Hạ tầng mục tiêu:**
* **Cấu hình 1:** `2x NVIDIA 46GB VRAM` (~92–96GB tổng, ví dụ RTX A6000 Ampere hoặc RTX 6000 Ada) — chạy với `--tensor-parallel-size 2`.
* **Cấu hình 2 (Ưu tiên số 1):** `1x NVIDIA 96GB VRAM` (ví dụ RTX PRO 6000 Blackwell 96GB / H100 NVL 94GB / GH200 96GB) — chạy với `--tensor-parallel-size 1` (không mất chi phí truyền dữ liệu qua PCIe giữa 2 card, tốc độ sinh token nhanh hơn ~20%–35% và hỗ trợ phần cứng gốc cho FP8 / MXFP4).

---

## 1. Giải Quyết Câu Hỏi Quan Trọng: Chạy Terminal-Bench `4.1` Hay `2.0 / 2.1`?

Bạn phát hiện rất chuẩn: hiện tại trên [tbench.ai](https://www.tbench.ai) đã có **Terminal-Bench 4.1** (nâng cấp từ 4.0, và song hành cùng nhánh 2.0 / 2.1). Cả hai nhánh đều chạy trên **cùng một công cụ duy nhất là `Harbor` (`harbor run`)**, nhưng có sự khác biệt chiến lược rất lớn khi làm Paper:

| Đặc điểm | Terminal-Bench 4.1 (`@4.1.0`) | Terminal-Bench 2.1 *(bản vá sạch lỗi của 2.0)* |
| :--- | :--- | :--- |
| **Số lượng & Cấu trúc Task** | **66 tasks** thuộc 7 miền (Software, Science, ML, Ops, Security, Hardware, Media). Có bản **63 tasks CPU-only** (loại 3 task đòi H100 bên trong Docker). | **89 tasks** thực tế (SysAdmin, compile, debug, data, security). Bản `2.1` đã vá ~24 task lỗi Dockerfile/timeout của bản `2.0` gốc. |
| **Chống gian lận (Verifier)** | Có `RewardKit` (`Worker` subprocess cô lập) chống hoàn toàn agent đọc trộm file test / reward hacking. | Kiểm tra trạng thái container tiêu chuẩn. |
| **Cách Closed LLM báo cáo điểm** | Các hãng lớn thường nộp bằng **Agent độc quyền** (`Opus 5.5 + Claude Code`: **65.8%**, `Gemini 4 Carbon + Antigravity CLI`: **64.5%**, `GPT-6.2 Astra + Codex`: **62.1%**, `Copilot Fusion`: **71.2%**). Có mốc mở `Qwen4 Max + mini-SWE-agent`: **45.2%**. | Có rất nhiều số liệu chuẩn hóa chạy trên **cùng 1 Reference Agent mở `terminus-2`** (`Claude Opus 4.6–4.8`: **62.9%–66.1%**, `Gemini 3.1 Pro`: **65.6%–70.7%**, `GPT-5.3-Codex`: **68.5%**, `Claude Sonnet`: **51.5%–58.5%**). |
| **Rủi ro khi chạy OS LLM 30B–120B** | **Rất khó:** Nếu model 30B bị rớt xuống quá sát sàn (<5%–10%), sẽ khó thấy chênh lệch rõ khi làm Ablation. | **Độ phân hóa đẹp:** Nhóm 30B–120B trải đều trong khoảng ~15%–50%, rất dễ đo mức cải thiện khi thử nghiệm phương pháp mới. |

### Quyết định tối ưu nhất cho Paper của bạn:
1. **Dùng `Terminal-Bench 4.1 (bản 63-task CPU-only)` làm Benchmark chính (Primary Frontier Benchmark):** Mới nhất, chỉ 63 tasks nên chạy gọn, không ai bắt bẻ được chuyện benchmark cũ hay bão hòa, và **bắt buộc dùng bản 63-task CPU-only** để các Docker container không tranh giành GPU VRAM với `vLLM`!
2. **Chạy kèm `Terminal-Bench 2.1` (chứ không dùng 2.0 gốc còn lỗi Dockerfile) dưới agent `terminus-2` làm Benchmark đối chứng chuẩn hóa (Controlled Reference Baseline):** Giúp bạn có bảng so sánh **100% cùng Agent Harness (`terminus-2`)** với số liệu đã công bố của Closed LLMs mà không tốn 1 đồng chạy lại API của họ.
3. **Chọn 2 Agent mở cố định có sẵn trong `Harbor`:**
   * **`terminus-2`**: Reference CLI agent trung lập chính chủ của nhóm tác giả Terminal-Bench (tương tác trực tiếp qua `tmux`).
   * **`mini-swe-agent`**: Agent bash tối giản (~100 dòng code), giúp so trực tiếp với các mốc dùng `mini-SWE-agent` trên bảng xếp hạng 4.1 (như `Qwen4 Max`: 45.2%).

---

## 2. Danh Sách Model & Cấu Hình VRAM Chính Xác Cho 92GB–96GB VRAM

Trong Terminal-Bench, log dòng lệnh tích lũy rất dài qua nhiều bước, nên bạn **bắt buộc phải chừa ít nhất 20GB – 30GB VRAM cho KV-Cache** (đặt `--max-model-len 32768` hoặc `65536`, tuyệt đối không để 8192 vì agent sẽ đứt gánh giữa chừng!).

Dưới đây là 6 model phân khúc **Mid-to-Large (30B – 120B)** vừa khít quỹ **92GB (`2x 46GB`)** và **96GB (`1x 96GB`)**:

| STT | Model (Hugging Face ID) | Tổng / Active Params | Định dạng khuyên dùng | VRAM Chiếm (Weights) | VRAM Dư Cho KV-Cache (trên 96GB) | Ghi chú đặc biệt |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `Qwen/Qwen4-35B-A3B` *(hoặc bản `-FP8`)* | ~35B / **3.8B** (Hybrid MoE, 1M ctx) | **BF16 gốc** *(hoặc FP8)* | ~70 GB *(FP8: ~36 GB)* | ~24 GB *(FP8: ~58 GB)* | **Ứng viên số 1 cho TB 4.1:** Đã ghi nhận **~21.2%** trên TB 4.1 — không lo chạm sàn 0%, chạy cực nhanh để làm Ablation! |
| **2** | `Qwen/Qwen3.8-27B` *(hoặc `Qwen/Qwen3-32B`)* | 27B–32B Dense | **BF16 gốc** *(hoặc FP8)* | ~54–64 GB *(FP8: ~28–33 GB)* | ~30–40 GB | Đại diện Dense tầm trung, kiểm soát linh hoạt **Thinking ON vs OFF**, đối chứng trực tiếp với MoE 35B-A3B. |
| **3** | `Qwen/Qwen3.6-35B-A3B` *(hoặc `Qwen3-30B-A3B`)* | ~30–35B / **3.3B** (MoE) | **BF16 gốc** | ~61–68 GB | ~26–33 GB | Đạt ~37.8%–51.5% trên TB 2.0, giúp so sánh sự tiến bộ giữa các thế hệ MoE tầm trung. |
| **4** | `openai/gpt-oss-120b` | 117B / **5.1B** (MoE) | **Native MXFP4** (gốc của hãng) | **~61 GB** (+2GB runtime) | **~33 GB** | Đạt ~14.2%–18.7% trên TB 2.0; dùng để đối chiếu họ open-weight Âu/Mỹ (lưu ý điểm trên 4.1 sẽ khá thấp). |
| **5** | `zai-org/GLM-4.5-Air` | 106B / **12B** (MoE) | **FP8 / INT4 (AWQ)** | ~56–60 GB (4-bit) | ~35 GB | Rất mạnh về terminal & coding, hỗ trợ hybrid thinking. |
| **6** | `meta-llama/Llama-3.3-70B-Instruct` *(hoặc `Llama-4-Scout-17B-16E-Instruct`)* | 70B Dense *(hoặc 109B / 17B MoE)* | **AWQ-INT4** *(hoặc FP8 cho 70B trên card 96GB)* | ~40 GB (70B INT4) / ~58 GB (109B INT4) | ~36–54 GB | Đại diện hệ sinh thái Meta để hoàn thiện bức tranh đa họ model. |

> **Lưu ý kiểm tra kiến trúc GPU trước khi gõ lệnh:**
> Chạy `nvidia-smi` trên máy `2x 46GB`:
> * Nếu là **RTX 6000 Ada** (48GB) hoặc máy **1x 96GB** (Blackwell / Hopper): Hỗ trợ phần cứng gốc cho **FP8** và **MXFP4**, bật thêm `--kv-cache-dtype fp8` trong vLLM sẽ nhân đôi dung lượng context!
> * Nếu máy `2x 46GB` là **RTX A6000 đời Ampere cũ** (Compute Capability 8.6): Không có nhân FP8 gốc $\to$ hãy dùng **BF16** cho nhóm 30B–32B và **AWQ/GPTQ 4-bit (Marlin kernel)** cho nhóm 70B–109B để đạt tốc độ cao nhất.

---

## 3. Hướng Dẫn Lệnh Chạy Thực Tế (Copy-Paste Workflow)

### Bước 1: Kiểm tra tài nguyên máy Host (CPU / RAM / Docker)
`vLLM` chạy trên GPU, còn các bài test của Terminal-Bench chạy trong **Docker trên CPU & System RAM**:
* Đảm bảo ổ cứng trống **$\ge$ 150–200 GB** (cho weights Hugging Face + Docker images của 63/89 tasks).
* Cài đặt `docker` (user hiện tại có quyền chạy `docker ps` không cần `sudo`) và `uv`:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv tool install harbor
  ```

### Bước 2: Khởi chạy Local Model Server bằng `vLLM`
* **Trường hợp chạy trên máy `1x 96GB VRAM` (`TP=1` — Khuyên dùng):**
  ```bash
  # Ví dụ 1: Chạy openai/gpt-oss-120b (Native MXFP4 ~61GB)
  vllm serve openai/gpt-oss-120b \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 65536 \
    --port 8000

  # Ví dụ 2: Chạy Qwen/Qwen3-32B (BF16 ~64GB)
  vllm serve Qwen/Qwen3-32B \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 32768 \
    --port 8000
  ```
* **Trường hợp chạy trên máy `2x 46GB VRAM` (`TP=2`):**
  Chỉ cần đổi `--tensor-parallel-size 2` (và nếu mainboard không có cầu NVLink gây chậm giao tiếp P2P qua PCIe, thêm cờ `--disable-custom-all-reduce`).

### Bước 3: Chạy `Harbor` kết nối vào `vLLM` Local
Mở terminal thứ hai, trỏ biến môi trường LiteLLM của Harbor về cổng `8000` của `vLLM`:

```bash
export OPENAI_API_BASE="http://localhost:8000/v1"
export OPENAI_API_KEY="local-vllm"

# 1. Smoke-test nhanh (chạy thử với độ song song thấp để kiểm tra Docker + Log)
# Lưu ý: Đặt --n-concurrent 2 nếu máy có 64GB RAM hệ thống; đặt 4 nếu máy có >= 128GB RAM hệ thống!

# Chạy Terminal-Bench 4.1 (ưu tiên bản CPU-only trên local Docker) với agent terminus-2:
harbor run \
  -d terminal-bench/terminal-bench@4.1.0 \
  -e docker \
  -a terminus-2 \
  -m openai/openai/gpt-oss-120b \
  --n-concurrent 2 \
  -k 3

# (Tùy chọn) Chạy đối chứng cùng model với mini-swe-agent:
harbor run \
  -d terminal-bench/terminal-bench@4.1.0 \
  -e docker \
  -a mini-swe-agent \
  -m openai/openai/gpt-oss-120b \
  --n-concurrent 2 \
  -k 3

# 2. Chạy đối chứng chuẩn hóa trên Terminal-Bench 2.1 với terminus-2:
harbor run \
  -d terminal-bench/terminal-bench-2-1 \
  -e docker \
  -a terminus-2 \
  -m openai/openai/gpt-oss-120b \
  --n-concurrent 4 \
  -k 3
```
*(Mẹo nhỏ về tên model `-m`: LiteLLM yêu cầu prefix `openai/` đằng trước tên model mà `vLLM` đang serve. Bạn kiểm tra chính xác chuỗi `id` trả về từ `curl http://localhost:8000/v1/models` rồi ghép `openai/<id>` vào cờ `-m`).*

---

## 4. Kế Hoạch 3 Pha Để Ra Kết Quả Empirical & Tìm Novelty

* **Pha 1 (Ngày 1–3) — Pilot & Calibration trên 1 Model (`Qwen3-32B` hoặc `gpt-oss-120b`):**
  * Chạy 1 lượt (`-k 1`) trên **Terminal-Bench 4.1 (CPU-only)** và **Terminal-Bench 2.1** với `terminus-2`.
  * Kiểm tra xem điểm của model trên `4.1` rơi vào khoảng nào (ví dụ nếu đạt **12%–30%** thì `4.1` phân hóa cực đẹp, dùng `4.1` làm mặt trận chính luôn; nếu quá thấp <5% thì giữ cả `2.1` + `4.1` song song).
* **Pha 2 (Ngày 4–10) — Full Empirical Matrix (6 Models $\times$ `-k 3` trials):**
  * Chạy đủ `-k 3` lần lặp cho mỗi model để tính **Mean $\pm$ CI**, **`Pass@1`** (trung bình 1 lần chạy), **`Pass@3`** (giải được ít nhất 1/3 lần), và **`Pass^3`** (cả 3/3 lần đều giải đúng).
  * Riêng trên `Qwen3-32B`, chạy tách biệt cấu hình **Thinking ON** vs. **Thinking OFF** và thử đổi `terminus-2` vs. `mini-swe-agent`.
* **Pha 3 (Ngày 11–14) — Mổ Xẻ Log Trajectory Trong Thư Mục Output Của Harbor:**
  * Viết 1 script Python đọc toàn bộ file log `tmux` / trajectory JSON do Harbor xuất ra, thống kê theo **7 miền của Terminal-Bench 4.1** (Software, Science, ML, Ops, Security, Hardware, Media) và đếm tần suất 5 nguyên nhân gãy:
    1. **Tràn context (`max_model_len`) do output lệnh bash quá rác** (ví dụ `cat` file lớn, log compile dài hàng chục ngàn dòng);
    2. **Kẹt vòng lặp sửa lỗi (Error-Recovery Loop)**: chạy lệnh lỗi $\to$ sửa mò $\to$ lỗi y hệt lặp >5 lần;
    3. **Dừng sớm / Tự tin ảo (Premature Exit)**: sửa code/config xong nhưng không chạy lệnh verify lại đã thoát báo thành công;
    4. **Gãy trạng thái ở kiến trúc MoE thưa** (`30B-A3B` / `80B-A3B` / `gpt-oss-120b` so với Dense `32B` / `70B`);
    5. **Over-thinking**: model tốn hết quota token vào thẻ `<think>` mà thực hiện quá ít lệnh bash thăm dò môi trường thực tế.

$\Rightarrow$ Ngay khi bảng thống kê lỗi Pha 3 hiện ra, bạn và anh Mạnh sẽ thấy ngay **nút thắt số 1 cần đánh để tạo Novelty** (ví dụ: *Context Pruning cho Terminal Logs*, *Execution-Triggered Branching/Verification*, hay *Adaptive Thinking Switch*) mà hoàn toàn không cần đụng tới Distillation tốn kém.
