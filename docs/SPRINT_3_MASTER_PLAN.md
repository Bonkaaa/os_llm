# PLAN TỔNG SPRINT 3 (A–Z): Vận Hành Thực Nghiệm Pha 1 (`saturn` Chính $\to$ `neptune` Sau)

Tài liệu này là **cẩm nang vận hành từng bước từ A–Z** cho **Sprint 3** (Thực nghiệm Pha 1 trả lời RQ1–RQ4), được thiết kế theo mô hình **chạy tuần tự 1 server một lúc** — lấy **`saturn` (2x NVIDIA 6000, `TP=2`) làm server chính chạy trước**, sau đó mới chuyển sang **`neptune` (1x H100, `TP=1`)** khi có slot.

---

## Mục Lục

1. [Tổng quan kiến trúc chạy & yêu cầu tài nguyên](#1-tổng-quan-kiến-trúc-chạy--yêu-cầu-tài-nguyên)
2. [Giai đoạn 0 — Chuẩn bị & đẩy code từ máy Windows](#2-giai-đoạn-0--chuẩn-bị--đẩy-code-từ-máy-windows)
3. [Giai đoạn 1 — Khảo sát phần cứng & cài đặt trên `saturn`](#3-giai-đoạn-1--khảo-sát-phần-cứng--cài-đặt-trên-saturn)
4. [Giai đoạn 2 — Chạy nghiệm thu `smoke` trên `saturn`](#4-giai-đoạn-2--chạy-nghiệm-thu-smoke-trên-saturn)
5. [Giai đoạn 3 — Chạy `pilot` & kiểm tra Sanity Gate trên `saturn`](#5-giai-đoạn-3--chạy-pilot--kiểm-tra-sanity-gate-trên-saturn)
6. [Giai đoạn 4 — Chạy Full `phase1` trên `saturn` & đẩy kết quả lên Git](#6-giai-đoạn-4--chạy-full-phase1-trên-saturn--đẩy-kết-quả-lên-git)
7. [Giai đoạn 5 — Chuyển sang `neptune` (sau khi xong `saturn`)](#7-giai-đoạn-5--chuyển-sang-neptune-sau-khi-xong-saturn)
8. [Giai đoạn 6 — Tổng hợp trên Windows, Human Audit & Decision Gate](#8-giai-đoạn-6--tổng-hợp-trên-windows-human-audit--decision-gate)
9. [Phụ lục — Lệnh theo dõi, xử lý lỗi & dọn dung lượng nhanh](#9-phụ-lục--lệnh-theo-dõi-xử-lý-lỗi--dọn-dung-lượng-nhanh)

---

## 1. Tổng quan kiến trúc chạy & yêu cầu tài nguyên

* **Nguồn tải model:** `vllm serve` tự động tải trực tiếp từ **Hugging Face Hub** về thư mục `HF_HOME` (có tăng tốc bằng `hf_transfer`).
* **Tự động chọn checkpoint theo GPU:** `os-llm-agent build-vllm-cmd` đọc compute capability của GPU:
  * `sm89` (RTX 6000 Ada) / `sm90` (H100) $\to$ dùng `hf_repo_fp8_or_native`.
  * `sm86` (RTX A6000 Ampere) $\to$ tự fallback sang `hf_repo_bf16_or_awq_fallback` và thêm `--disable-custom-all-reduce` nếu không có NVLink.
* **Yêu cầu ổ cứng trống:**
  * `01_preflight.sh` bắt buộc tối thiểu **150 GB trống** tại `HF_HOME` và `DockerRootDir`.
  * Khuyến nghị thực tế trên `saturn`: **350–400 GB trống** để chạy thoải mái cả 3 model (`M2`, `M3`, `M6`) + Docker images + `jobs/`. Nếu chỉ có **250–300 GB trống**, chạy cuốn chiếu từng model bằng `--only-model` rồi xóa cache model cũ (xem [Giai đoạn 4](#6-giai-đoạn-4--chạy-full-phase1-trên-saturn--đẩy-kết-quả-lên-git)).
* **Cơ chế chống mất tiến độ:** Mỗi job chạy xong được ghi dấu tại `.checkpoints/<RUN_ID>.done`. Nếu SSH rớt hoặc phải dừng ngang, chạy lại lệnh cũ sẽ tự bỏ qua các job đã xong.

---

## 2. Giai đoạn 0 — Chuẩn bị & đẩy code từ máy Windows

Chạy trong PowerShell tại thư mục repo `C:\os_llm`:

### Bước 0.1: Xác nhận test & config trên Windows
```powershell
.venv-dev\Scripts\pytest.exe -q
.venv-dev\Scripts\os-llm-agent.exe validate-configs
```
Cả 2 lệnh phải pass 100% (`0` lỗi).

### Bước 0.2: Chuẩn bị tài khoản Hugging Face
* Lấy `HF_TOKEN` (quyền Read) từ Hugging Face Settings.
* Vào trang `meta-llama/Llama-3.3-70B-Instruct` trên Hugging Face và bấm **Accept License** (bắt buộc cho `M6_llama33_70b` trên `saturn`).

### Bước 0.3: Commit & đẩy code lên Git remote
*(Bỏ qua lệnh `git remote add` nếu repo đã gắn remote sẵn.)*
```powershell
git status
git add .
git commit -m "chore: initial codebase for Sprint 1-2 ready for Sprint 3"
git branch -M main
git remote add origin <URL_REPO_GIT_CUA_BAN>
git push -u origin main
```

---

## 3. Giai đoạn 1 — Khảo sát phần cứng & cài đặt trên `saturn`

### Bước 1.1: SSH vào `saturn` & kiểm tra hạ tầng trước khi cài
```bash
ssh <user>@saturn

# 1. Kiểm tra GPU (đời card, VRAM trống, compute capability: 8.9 = Ada sm89, 8.6 = Ampere sm86)
nvidia-smi
nvidia-smi --query-gpu=index,name,memory.total,memory.used,compute_cap --format=csv
nvidia-smi topo -m

# 2. Kiểm tra RAM & CPU
free -h && nproc

# 3. Kiểm tra dung lượng ổ cứng các phân vùng (chọn phân vùng trống >= 300-400 GB cho HF_HOME)
df -h

# 4. Kiểm tra Docker chạy không cần sudo
docker info | grep -E "Docker Root Dir|Server Version"
docker run --rm hello-world
```
> **Lưu ý:** Nếu `docker info` báo lỗi quyền (`permission denied`), nhờ admin thêm user vào group `docker` (`sudo usermod -aG docker $USER` rồi đăng nhập lại) trước khi tiếp tục.

### Bước 1.2: Mở phiên `tmux` bền vững
Luôn thao tác cài đặt và chạy thực nghiệm bên trong `tmux` để không bị ngắt khi tắt máy cá nhân hoặc rớt SSH:
```bash
tmux new -s os_eval
```
* **Thoát tạm (để server chạy ngầm):** bấm `Ctrl+B`, thả ra rồi bấm `D`.
* **Vào xem lại sau:** `tmux attach -t os_eval`.

### Bước 1.3: Clone repo & cấu hình `.env`
```bash
git clone <URL_REPO_GIT_CUA_BAN> os_llm
cd os_llm

cp .env.example .env
nano .env
```
Điền nội dung tối thiểu cho `.env` (để trống `HF_HOME=` để toàn bộ weights lưu vào `<repo>/hf_cache`, **tuyệt đối nằm trong thư mục repo**):
```env
# Hugging Face authentication & cache location
# Để trống HF_HOME để tự lưu trong <repo>/hf_cache
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
HF_HOME=
HF_HUB_ENABLE_HF_TRANSFER=1

# Local vLLM server settings
VLLM_HOST=0.0.0.0
VLLM_PORT=8000

# Tùy chọn: nếu server có nhiều hơn 2 GPU, ghim đúng 2 card trống (VD: 0,1). Để trống nếu dùng hết.
CUDA_VISIBLE_DEVICES=

# Tùy chọn: tăng timeout chờ tải model lần đầu lên 30 phút (mặc định 900s = 15 phút)
VLLM_READY_TIMEOUT=1800

# Tùy chọn: chỉ điền nếu bước preflight cảnh báo container không phân giải được host.docker.internal
HARBOR_API_BASE_OVERRIDE=
```

### Bước 1.4: Chạy Bootstrap (chỉ chạy 1 lần duy nhất trên mỗi server)
```bash
bash scripts/steps/00_bootstrap.sh
```
Lệnh này sẽ tự động cài **toàn bộ công cụ và cache vào ngay bên trong thư mục repo** (không ghi ra `$HOME`): `uv` vào `.tools/bin/`, `harbor` vào `.tools/uv-tools/`, `.venv-vllm`, `.venv-eval`, các thư mục `.cache/`, `hf_cache/`, `logs/`, `.pids/`, `.checkpoints/`, `jobs/`, `results/exported/`, và kiểm tra Docker.

### Bước 1.5: Chạy Preflight kiểm tra an toàn
```bash
bash scripts/steps/01_preflight.sh --server saturn
```
**Kiểm tra đầu ra của Preflight:**
1. GPU count khớp `2` card và VRAM đang dùng `< 2048 MiB`.
2. `HF_HOME` và `DockerRootDir` đều trống `>= 150 GB`.
3. Ghi ra `.pids/env_runtime.sh` với giá trị `N_CONCURRENT` tự tính từ RAM trống.
4. **Kiểm tra dòng cảnh báo `host.docker.internal` (quan trọng cho job `S-4` dùng `mini-swe-agent`):**
   * Nếu thấy `WARN: Containers cannot resolve host.docker.internal automatically`, lấy IP gateway của `docker0`:
     ```bash
     ip -4 addr show docker0 | grep -oP '(?<=inet\s)\d+(\.\d+){3}'
     ```
     Rồi điền vào `.env`: `HARBOR_API_BASE_OVERRIDE=http://<IP_DOCKER0>:8000/v1` (ví dụ `http://172.17.0.1:8000/v1`).

---

## 4. Giai đoạn 2 — Chạy nghiệm thu `smoke` trên `saturn`

Mục tiêu: chạy thử 3 bài nhẹ (`tb41_smoke3`, `k=1`) với `M2_qwen38_27b` để xác nhận toàn bộ chuỗi `preflight -> start_vllm -> harbor -> stop_vllm -> export_sync` thông suốt 100%.

### Bước 2.1: (Tùy chọn) Kiểm tra lệnh `vllm serve` sẽ chạy
```bash
.venv-eval/bin/python -m os_llm_agent.cli build-vllm-cmd --server saturn --model M2_qwen38_27b
```
Xem nhanh repo Hugging Face được chọn (`FP8` nếu `sm89`, `BF16` nếu `sm86`) và cờ `--tensor-parallel-size 2`.

### Bước 2.2: Chạy `smoke`
```bash
bash scripts/run_saturn.sh --mode smoke
```
*(Lần đầu sẽ tốn thêm thời gian tải weights `M2_qwen38_27b` về `HF_HOME`; sau khi tải xong chỉ mất ~10–12 phút).*

### Bước 2.3: Nghiệm thu sau `smoke`
```bash
# 1. Xác nhận VRAM đã được giải phóng sạch (< 1024 MiB)
nvidia-smi

# 2. Xác nhận checkpoint và file export đã sinh đủ
ls -la .checkpoints/
ls -la results/exported/saturn/
cat results/exported/saturn/runs_index.json
```
Chỉ sang Giai đoạn 3 khi `smoke` hoàn tất sạch và `runs_index.json` ghi nhận đủ 3 tasks với `harness_error = 0`.

---

## 5. Giai đoạn 3 — Chạy `pilot` & kiểm tra Sanity Gate trên `saturn`

Mục tiêu: chạy 1 lượt (`k=1`) toàn bộ 63 bài CPU-only của Terminal-Bench 4.1 (`S-1_pilot_tb41`) trên `M2_qwen38_27b` trước khi đốt GPU cho `k=3`.

### Bước 3.1: Chạy `pilot`
```bash
bash scripts/run_saturn.sh --mode pilot
```

### Bước 3.2: Kiểm tra Sanity Gate sau `pilot`
```bash
cat results/exported/saturn/runs_index.json

# Kiểm tra nhanh tỷ lệ harness_error và Pass@1 từ file nén trials.jsonl.gz
.venv-eval/bin/python - <<'PY'
import gzip, json
from pathlib import Path

for p in sorted(Path("results/exported/saturn").glob("*/trials.jsonl.gz")):
    rows = [json.loads(line) for line in gzip.open(p, "rt", encoding="utf-8")]
    total = len(rows)
    passed = sum(1 for r in rows if r.get("resolved"))
    herr = [r["task_id"] for r in rows if r.get("status") == "harness_error"]
    print(f"{p.parent.name}: total={total}, pass={passed} ({passed/max(total,1)*100:.1f}%), harness_errors={len(herr)}")
    if herr:
        print("  harness_error tasks:", herr)
PY
```

**Điều kiện qua Sanity Gate:**
1. `harness_errors == 0` (hoặc không có bài nào fail do đòi GPU/lỗi Docker).
   * Nếu phát hiện thêm task đòi GPU ngoài 3 bài đang loại trong `configs/benchmarks/tb41_gpu_excluded.txt`, dừng lại cập nhật danh sách exclude trên Windows, commit/push rồi `git pull` lại lên `saturn` trước khi chạy `phase1`.
2. Tốc độ chạy và `Pass@1` sơ bộ nằm trong vùng hợp lý (`~15%–25%` trên TB 4.1).

---

## 6. Giai đoạn 4 — Chạy Full `phase1` trên `saturn` & đẩy kết quả lên Git

### Danh sách 9 jobs trong `phase1` của `saturn` (`configs/servers/saturn.yaml`)

| Nhóm | Job ID | Model | Suite | Agent | Thinking | `k` | Mục tiêu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M2** | `S-2_main_m2_on_tb41` | `M2_qwen38_27b` | `tb41_cpu` (63) | `terminus-2` | `on` | `3` | Dense baseline (TB 4.1) |
| **M2** | `S-2_main_m2_on_tb21` | `M2_qwen38_27b` | `tb21_full` (89) | `terminus-2` | `on` | `3` | Dense baseline (TB 2.1) |
| **M2** | `S-3_ctrl_m2_off_tb41` | `M2_qwen38_27b` | `tb41_cpu` (63) | `terminus-2` | `off` | `3` | Đối chứng Thinking OFF (TB 4.1) |
| **M2** | `S-3_ctrl_m2_off_tb21` | `M2_qwen38_27b` | `tb21_full` (89) | `terminus-2` | `off` | `3` | Đối chứng Thinking OFF (TB 2.1) |
| **M2** | `S-4_ctrl_m2_agent` | `M2_qwen38_27b` | `tb41_cpu` (63) | `mini-swe-agent` | `on` | `3` | Đối chứng Harness Sensitivity |
| **M3** | `S-5_main_m3_tb41` | `M3_qwen36_35b_a3b` | `tb41_cpu` (63) | `terminus-2` | `on` | `3` | MoE thế hệ 3.6 (TB 4.1) |
| **M3** | `S-5_main_m3_tb21` | `M3_qwen36_35b_a3b` | `tb21_full` (89) | `terminus-2` | `on` | `3` | MoE thế hệ 3.6 (TB 2.1) |
| **M6** | `S-6_main_m6_tb41` | `M6_llama33_70b` | `tb41_cpu` (63) | `terminus-2` | `default` | `3` | Meta Dense 70B (TB 4.1) |
| **M6** | `S-6_main_m6_tb21` | `M6_llama33_70b` | `tb21_full` (89) | `terminus-2` | `default` | `3` | Meta Dense 70B (TB 2.1) |

### Cách A — Chạy 1 lệnh tự động toàn bộ hàng đợi (khi ổ cứng trống $\ge$ 350–400 GB)
```bash
bash scripts/run_saturn.sh --mode phase1
```
Nhấn `Ctrl+B` rồi `D` để thoát `tmux` cho chạy nền qua đêm.

### Cách B — Chạy cuốn chiếu từng model (khuyên dùng nếu ổ cứng chỉ còn 250–300 GB)
Chạy xong model nào, đẩy kết quả lên Git và xóa cache model cũ trước khi chạy model tiếp theo:
```bash
# 1. Chạy toàn bộ 5 jobs của M2_qwen38_27b
bash scripts/run_saturn.sh --mode phase1 --only-model M2_qwen38_27b

# Push backup ngay sau khi xong M2
git add results/exported/saturn/
git commit -m "results(saturn): complete M2_qwen38_27b phase1"
git push origin main

# (Tùy chọn nếu thiếu ổ cứng) Xóa cache weights của M2 ngay trong <repo>/hf_cache
rm -rf ./hf_cache/hub/models--Qwen--Qwen3.8-27B*

# 2. Chạy toàn bộ 2 jobs của M3_qwen36_35b_a3b
bash scripts/run_saturn.sh --mode phase1 --only-model M3_qwen36_35b_a3b
git add results/exported/saturn/
git commit -m "results(saturn): complete M3_qwen36_35b_a3b phase1"
git push origin main
rm -rf ./hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B*

# 3. Chạy toàn bộ 2 jobs của M6_llama33_70b
bash scripts/run_saturn.sh --mode phase1 --only-model M6_llama33_70b
git add results/exported/saturn/
git commit -m "results(saturn): complete M6_llama33_70b phase1"
git push origin main
```

### Bước 4.2: Xác nhận đẩy đủ kết quả `saturn` lên Git (nếu dùng Cách A)
```bash
git status
git pull --rebase origin main
git add results/exported/saturn/
git commit -m "results(saturn): complete phase1 empirical runs (M2, M3, M6)"
git push origin main
```
> **Tuyệt đối không commit** `jobs/`, `logs/`, `.env`, `.checkpoints/`, `.pids/`.

---

## 7. Giai đoạn 5 — Chuyển sang `neptune` (sau khi xong `saturn`)

Khi `saturn` đã hoàn tất (hoặc bạn chuyển slot sang `neptune` — 1x H100, `TP=1`), thực hiện tuần tự các bước tương tự cho 3 model còn lại (`M1_qwen4_35b_a3b`, `M4_gpt_oss_120b`, `M5_glm45_air`):

```bash
ssh <user>@neptune
tmux new -s os_eval

# 1. Clone (hoặc git pull nếu đã có) & cấu hình .env
git clone <URL_REPO_GIT_CUA_BAN> os_llm
cd os_llm
cp .env.example .env
nano .env   # Điền HF_TOKEN, VLLM_READY_TIMEOUT=1800, để trống HF_HOME= để lưu trong <repo>/hf_cache

# 2. Bootstrap & Preflight (chạy 1 lần)
bash scripts/steps/00_bootstrap.sh
bash scripts/steps/01_preflight.sh --server neptune

# 3. Smoke (~10 phút) -> Pilot (k=1 trên TB 4.1 + TB 2.1)
bash scripts/run_neptune.sh --mode smoke
bash scripts/run_neptune.sh --mode pilot
# Kiểm tra Sanity Gate giống Bước 3.2!

# 4. Full Phase 1 (7 jobs: N-2, N-3, N-4, N-5)
bash scripts/run_neptune.sh --mode phase1
# (Hoặc chạy từng model với --only-model M1_qwen4_35b_a3b / M4_gpt_oss_120b / M5_glm45_air)

# 5. Đẩy kết quả nén của neptune lên Git
git pull --rebase origin main
git add results/exported/neptune/
git commit -m "results(neptune): complete phase1 empirical runs (M1, M4, M5)"
git push origin main
```

---

## 8. Giai đoạn 6 — Tổng hợp trên Windows, Human Audit & Decision Gate

Quay lại máy cá nhân **Windows** (PowerShell tại `C:\os_llm`):

### Bước 6.1: Kéo toàn bộ kết quả nén & sinh bảng biểu + sheet chấm chéo
```powershell
git pull origin main

# Tổng hợp dữ liệu từ cả saturn và neptune -> xuất Tables 1-3, Figures 1-4 và human_audit_sheet.md
.venv-dev\Scripts\python.exe scripts\04_build_paper_artifacts.py --with-audit-sheet
```
*(Nếu muốn xuất riêng hoặc đổi số mẫu mỗi nhóm lỗi `FM1`–`FM6`, dùng: `.venv-dev\Scripts\os-llm-agent.exe export-human-audit --per-mode 5 --seed 42`.)*

### Bước 6.2: Kiểm tra bộ sản phẩm sinh ra trong `results/summary/`
* Bảng số liệu: `table1_overall_and_domains.{tex,md}`, `table2_architecture_and_thinking.{tex,md}`, `table3_stability_latent_gap.{tex,md}`
* Biểu đồ PDF: `fig1_domain_gap.pdf`, `fig2_horizon_decay.pdf`, `fig3_failure_modes_stacked.pdf`, `fig4_thinking_token_pareto.pdf`
* Bảng kiểm chứng thủ công: `human_audit_sheet.md` (30 ca mẫu: 5 ca/nhóm `FM1`–`FM6`)

### Bước 6.3: Kiểm chứng thủ công & chốt Decision Gate cho Sprint 4
1. Mở `results/summary/human_audit_sheet.md`, chấm tay 30 ca mẫu để kiểm tra độ đồng thuận với bộ phân loại tự động (mục tiêu **Cohen's $\kappa \ge 0.80$**).
2. Đối chiếu kết quả với 4 ngưỡng quyết định để chốt **2–3 module chủ lực** sẽ code trong Sprint 4:
   * `Latent Gap (Pass@3 - Pass@1) >= 10%` và `FM3 >= 20%` $\to$ bật **`PreExitVerifier`**
   * Task dài (`> 15 turns`) tụt `> 50%` kèm `FM1` cao $\to$ bật **`ContextCompactor`**
   * `FM2 + FM5 >= 20%` $\to$ bật **`LoopBreaker`**
   * `Thinking ON` thắng bài khó nhưng tốn gấp `> 3x` token/timeout ở bước thăm dò $\to$ bật **`AdaptiveThinkingController`**
3. Commit `results/summary/` lên Git và chốt văn bản 1 trang với mentor trước khi bắt đầu Sprint 4.

---

## 9. Phụ lục — Lệnh theo dõi, xử lý lỗi & dọn dung lượng nhanh

### Theo dõi tiến độ khi pipeline đang chạy
```bash
# Xem log tổng của pipeline theo thời gian thực
tail -f logs/pipeline_saturn_$(date +%Y%m%d).log

# Xem log vLLM của model đang tải/chạy
tail -f logs/vllm_*.log

# Xem danh sách job đã hoàn tất
ls -la .checkpoints/

# Xem GPU, VRAM, công suất và số container Docker đang chạy
nvidia-smi
docker ps
```

### Xử lý sự cố thường gặp
* **Tải model lần đầu lâu hơn 15 phút (vLLM timeout):**
  * Tăng `VLLM_READY_TIMEOUT=3600` trong `.env`, hoặc tải trước bằng CLI trong `.venv-vllm` (nhớ trỏ `HF_HOME` vào repo):
    ```bash
    HF_HOME="$(pwd)/hf_cache" .venv-vllm/bin/hf download Qwen/Qwen3.8-27B
    ```
  * Sau đó chạy lại đúng lệnh `bash scripts/run_saturn.sh --mode ...` (hệ thống tự resume).
* **Muốn dừng khẩn cấp và đảm bảo nhả sạch VRAM:**
  ```bash
  bash scripts/steps/04_stop_vllm.sh
  nvidia-smi
  ```
* **Muốn chạy lại bắt buộc 1 job dù đã có checkpoint:**
  ```bash
  bash scripts/steps/03_run_harbor.sh \
    --server saturn --model M2_qwen38_27b --suite tb41_cpu \
    --agent terminus-2 --thinking on --k 3 --force
  ```
* **Xuất lại file nén thủ công (không cần chạy lại Harbor):**
  ```bash
  bash scripts/steps/05_export_sync.sh --server saturn
  ```
* **Giải phóng dung lượng đĩa sau khi đã `export` và `git push` xong kết quả:**
  ```bash
  # Xóa raw jobs nặng và cache trong repo (chỉ làm SAU KHI results/exported/<server>/ đã push lên Git!)
  rm -rf jobs/*
  rm -rf hf_cache/hub/models--*
  ```
  > **Lưu ý trên server dùng chung:** Không chạy `docker container prune -f` hay `docker image prune -f` toàn cục để tránh xóa nhầm container/image của người khác.
