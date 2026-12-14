# IMPLEMENTATION PLAN (TỔNG THỂ): Hệ Thống Thực Nghiệm Đa Server (`neptune` & `saturn`) Cho OS-LLM Agent

**Phiên bản:** v2.0 (Cập nhật kiến trúc Bash-Only Pipeline cho 2 servers `neptune` & `saturn`)  
**Ngày cập nhật:** 07/12/2026  
**Mô hình vận hành thực tế:**
* **Local Machine (Windows / IDE):** Viết code, chỉnh cấu hình YAML, chạy `pytest`, tổng hợp bảng LaTeX/biểu đồ từ file kết quả nén, `git commit` & `git push`.
* **Remote GPU Servers (Chỉ có Bash Shell qua SSH — Không IDE):** `git pull` $\to$ gõ **1 câu lệnh Bash duy nhất** trong `tmux` để tự động chạy toàn bộ chu trình (*Preflight $\to$ Start vLLM $\to$ Healthcheck $\to$ Run Harbor $\to$ Stop vLLM & Dọn Docker $\to$ Chuyển qua Model tiếp theo $\to$ Nén kết quả gọn nhẹ đẩy ngược lên Git*).
  * **Server `neptune`:** `1x NVIDIA H100` (~94–96GB VRAM, Hopper `sm90`, `TP=1`, hỗ trợ phần cứng gốc `FP8` & `MXFP4`).
  * **Server `saturn`:** `2x NVIDIA 6000` (~46–48GB VRAM/card $\to$ ~92–96GB tổng, `TP=2`, tự động nhận diện Ada `sm89` hoặc Ampere `sm86`).

---

## 1. Kiến Trúc Thư Mục Toàn Repository

```text
os_llm/
├── .gitignore
├── .env.example                      # Biến môi trường mẫu (HF_TOKEN, VLLM_PORT...)
├── README.md                         # Điều hướng tổng thể của repository
├── pyproject.toml                    # Khai báo package `os_llm_agent` + CLI tools
│
├── docs/
│   ├── plan/                         # TOÀN BỘ KẾ HOẠCH NGHIÊN CỨU & TRIỂN KHAI TỪNG SPRINT
│   │   ├── IMPLEMENTATION_PLAN.md    # (File này) Kiến trúc kỹ thuật tổng thể
│   │   ├── MASTER_PLAN_OS_LLM_AGENT_RESEARCH.md
│   │   ├── empirical_study_plan_os_llm_agent.md
│   │   ├── terminal_bench_empirical_runbook.md
│   │   ├── sprint_1_server_infra_and_bash_pipelines.md
│   │   ├── sprint_2_atif_parser_metrics_and_diagnostics.md
│   │   ├── sprint_3_empirical_execution_saturn_neptune.md
│   │   ├── sprint_4_modular_agent_novelty_dev.md
│   │   └── sprint_5_final_ablation_and_paper_package.md
│   └── report/                       # CÁC BÁO CÁO KHẢO SÁT TÀI LIỆU & NOVELTY
│       ├── research_report_os_llm_agent.md
│       ├── where_are_we_os_llm_agent.md
│       └── novelty_directions_enterprise_os_agent.md
│
├── configs/
│   ├── servers/
│   │   ├── neptune.yaml              # Cấu hình riêng cho neptune (1x H100, TP=1, queue M1, M4, M5)
│   │   └── saturn.yaml               # Cấu hình riêng cho saturn (2x 6000, TP=2, queue M2, M3, M6)
│   ├── models/
│   │   └── model_registry.yaml       # Thông số 6 models (checkpoint theo arch GPU, max_len, sampling)
│   ├── benchmarks/
│   │   ├── tb41_gpu_excluded.txt     # 3 task đòi GPU H100 cần exclude để chạy đúng 63 CPU-only tasks
│   │   ├── tb41_smoke3.txt           # 3 task nhẹ chạy nghiệm thu hệ thống < 10 phút
│   │   └── tb21_dev30.txt            # 30 task phân tầng của TB 2.1 dùng làm tập Dev ở Sprint 4
│   └── baselines/
│       └── official_leaderboard.yaml # Điểm chuẩn Closed Frontier & Flagship OS trên tbench.ai
│
├── scripts/                          # HỆ THỐNG BASH SCRIPTS TÁCH RỜI + PIPELINE TỔNG
│   ├── run_neptune.sh                # [1-CLICK ENTRYPOINT] Chạy toàn bộ pipeline trên server neptune
│   ├── run_saturn.sh                 # [1-CLICK ENTRYPOINT] Chạy toàn bộ pipeline trên server saturn
│   ├── lib/
│   │   └── common.sh                 # Hàm dùng chung (logging có timestamp, trap dọn tiến trình, check lỗi)
│   └── steps/                        # CÁC SCRIPT BƯỚC ĐƠN LẺ (Có thể chạy độc lập từng bước khi cần)
│       ├── 00_bootstrap.sh           # Cài uv, dựng .venv-vllm & .venv-eval, cài harbor, kiểm tra Docker
│       ├── 01_preflight.sh           # Check GPU arch, VRAM, RAM, Disk >= 200GB, sinh thông số N_CONCURRENT
│       ├── 02_start_vllm.sh          # Bật vLLM chạy ngầm cho 1 model, lưu PID, đợi healthcheck & smoke prompt
│       ├── 03_run_harbor.sh          # Chạy Harbor cho 1 tổ hợp (model, suite, agent, thinking, k), có cơ chế resume
│       ├── 04_stop_vllm.sh           # Tắt sạch vLLM, chờ giải phóng VRAM < 1GB, dọn Docker containers mồ côi
│       └── 05_export_sync.sh         # Nén dữ liệu ATIF thành file nhẹ vào results/exported/<server>/ để git push
│
├── src/
│   └── os_llm_agent/
│       ├── __init__.py
│       ├── cli.py                    # Giao diện dòng lệnh Python hỗ trợ bash scripts đọc YAML & xử lý dữ liệu
│       ├── utils/
│       │   ├── config_loader.py      # Pydantic schemas đọc configs/servers/ & configs/models/
│       │   └── vllm_helper.py        # Sinh chuỗi cờ vLLM chuẩn xác theo GPU arch (sm86/sm89/sm90) + test API
│       ├── analysis/                 # Sprint 2: ATIF Parser, Pass@k/Bootstrap/McNemar, FM1-FM6, LaTeX/Plots
│       │   ├── atif_parser.py
│       │   ├── exporter.py           # Nén kết quả từng server thành `.jsonl.gz` gọn nhẹ (<10MB) để đồng bộ qua Git
│       │   ├── metrics.py
│       │   ├── failure_taxonomy.py
│       │   ├── tables.py
│       │   └── plots.py
│       └── agents/                   # Sprint 4: Custom Harbor Agent (`BaseAgent`) cho Pha Cải tiến & Ablation
│           ├── modular_terminus.py
│           ├── context_compactor.py
│           ├── loop_breaker.py
│           ├── pre_exit_verifier.py
│           └── adaptive_thinking.py
│
├── tests/                            # Unit tests chạy ngay trên máy Windows trước khi push code lên server
├── logs/                             # (Git-ignored) Log của vLLM daemon & bash pipeline trên server
├── jobs/                             # (Git-ignored) Raw output nặng của Harbor trên từng server
└── results/
    ├── exported/                     # (Tracked in Git) Dữ liệu đã trích xuất gọn nhẹ từ `neptune/` và `saturn/`
    │   ├── neptune/
    │   └── saturn/
    └── summary/                      # (Tracked in Git) Bảng CSV/LaTeX & Biểu đồ PDF gộp chung cả 2 servers
```

---

## 2. Phân Chia Tải Công Việc Giữa 2 Server `neptune` & `saturn`

Việc có đồng thời 2 servers giúp chúng ta **cắt đôi thời gian chạy thực nghiệm** bằng cách phân bổ đúng thế mạnh kiến trúc phần cứng của từng máy:

| Server | Phần cứng | Thế mạnh kỹ thuật | Dàn Model Phụ Trách Chính (Pha 1) | Vai trò ở Pha 2 (Novelty & Ablation) |
| :--- | :--- | :--- | :--- | :--- |
| **`neptune`** | **1x NVIDIA H100** (~94–96GB, `sm90`, `TP=1`) | Không nghẽn PCIe, nhân Hopper chạy **Native FP8 & MXFP4** cực nhanh. | - **`M1`:** `Qwen/Qwen4-35B-A3B-FP8`<br>- **`M4`:** `openai/gpt-oss-120b` (Native MXFP4)<br>- **`M5`:** `zai-org/GLM-4.5-Air` (FP8/AWQ) | Chạy tập Dev `tb21_dev30` và chạy Full Ablation Matrix (`k=5`) trên **MoE Backbone (`M1`)**. |
| **`saturn`** | **2x NVIDIA 6000** (~92–96GB tổng, `TP=2`) | Dồi dào VRAM cho **BF16 27B–35B** và **AWQ-INT4 70B–109B**. | - **`M2`:** `Qwen/Qwen3.8-27B` (BF16 — cả `Thinking ON` & `OFF`)<br>- **`M3`:** `Qwen/Qwen3.6-35B-A3B` (BF16)<br>- **`M6`:** `Llama-3.3-70B-Instruct` (AWQ-INT4) | Chạy kiểm chứng tính tổng quát (`k=5`) của phương pháp mới trên **Dense Backbone (`M2`)**. |

---

## 3. Luồng Thao Tác Chuẩn Không Cần IDE Trên Server (Git-Driven Workflow)

1. **Ở máy cá nhân (Windows):** Code hoàn tất từng Sprint $\to$ chạy `pytest` pass 100% $\to$ `git push origin main`.
2. **SSH vào `neptune` (mở `tmux new -s eval`):**
   ```bash
   git pull origin main
   bash scripts/steps/00_bootstrap.sh          # Chỉ chạy 1 lần duy nhất lúc mới dựng server
   bash scripts/run_neptune.sh --mode smoke    # Chạy kiểm tra 10 phút
   bash scripts/run_neptune.sh --mode phase1   # Chạy tự động toàn bộ hàng đợi của neptune
   ```
3. **SSH vào `saturn` (mở `tmux new -s eval` song song cùng lúc):**
   ```bash
   git pull origin main
   bash scripts/steps/00_bootstrap.sh
   bash scripts/run_saturn.sh --mode smoke
   bash scripts/run_saturn.sh --mode phase1    # Chạy tự động toàn bộ hàng đợi của saturn
   ```
4. **Thu hoạch kết quả về máy cá nhân:**
   Cuối mỗi pipeline, bước `05_export_sync.sh` tự động trích xuất kết quả `ATIF` nặng hàng chục GB thành các file nén `.jsonl.gz` + `.csv` siêu nhẹ (<5–10MB) đặt vào `results/exported/neptune/` và `results/exported/saturn/`. Bạn chỉ cần gõ `git add results/exported && git commit -m "sync results" && git push` trên mỗi server, sau đó `git pull` về máy Windows để xuất toàn bộ bảng biểu LaTeX và đồ thị PDF!

---

## 4. Danh Sách Kế Hoạch Chi Tiết Từng Sprint (`docs/plan/sprint_*.md`)

Mỗi Sprint đã được đặc tả độc lập với đầy đủ đầu vào, danh sách file, giao diện CLI, logic xử lý lỗi và tiêu chí nghiệm thu (DoD):

1. **[Sprint 1 — Hạ tầng Đa Server & Hệ thống Bash Pipeline Tách Rời](sprint_1_server_infra_and_bash_pipelines.md)**
2. **[Sprint 2 — Engine Phân Tích ATIF, Đồng Bộ 2 Server & Chẩn Đoán Lỗi `FM1`–`FM6`](sprint_2_atif_parser_metrics_and_diagnostics.md)**
3. **[Sprint 3 — Vận Hành Thực Nghiệm Pha 1 Song Song Trên `neptune` & `saturn`](sprint_3_empirical_execution_saturn_neptune.md)**
4. **[Sprint 4 — Xây Dựng Custom Modular Agent (`BaseAgent`) & Tinh Chỉnh Novelty](sprint_4_modular_agent_novelty_dev.md)**
5. **[Sprint 5 — Đánh Giá Cuối (`k=5`), Full Ablation & Xuất Bản Thảo Paper](sprint_5_final_ablation_and_paper_package.md)**
