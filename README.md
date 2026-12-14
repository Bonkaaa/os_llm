# OS-LLM-Agent: Empirical Study & Agentic Enhancement for Mid-to-Large Open-Source LLMs

Repository nghiên cứu thực nghiệm có kiểm soát (controlled empirical study) và phát triển phương pháp nâng cao năng lực Autonomous Agent cho các mô hình Open-Source cỡ trung–lớn (**27B – 120B**) trên **Terminal-Bench 4.1 & 2.1** (`Harbor` + `vLLM`), vận hành tự động qua Bash pipeline trên hai cụm máy chủ GPU **`neptune` (1x H100)** và **`saturn` (2x NVIDIA 6000)**.

---

## Cấu Trúc Tài Liệu (`docs/`)

### 1. Kế Hoạch Nghiên Cứu & Triển Khai (`docs/plan/`)
* **Kế hoạch tổng thể:**
  * [docs/plan/IMPLEMENTATION_PLAN.md](docs/plan/IMPLEMENTATION_PLAN.md) — Kiến trúc kỹ thuật toàn repo, mô hình Bash-only 1-click và phân chia tải giữa `neptune` & `saturn`.
  * [docs/plan/MASTER_PLAN_OS_LLM_AGENT_RESEARCH.md](docs/plan/MASTER_PLAN_OS_LLM_AGENT_RESEARCH.md) — Đề cương nghiên cứu tổng thể (RQ1–RQ4, quy hoạch VRAM, khung chẩn đoán lỗi & hướng Novelty).
  * [docs/plan/terminal_bench_empirical_runbook.md](docs/plan/terminal_bench_empirical_runbook.md) — Sổ tay tham chiếu nhanh lệnh `vLLM` + `Harbor`.
  * [docs/plan/empirical_study_plan_os_llm_agent.md](docs/plan/empirical_study_plan_os_llm_agent.md) — Đối sánh đa benchmark cho Mid-to-Large OS LLMs.
* **Kế hoạch triển khai chi tiết từng Sprint:**
  * [docs/plan/sprint_1_server_infra_and_bash_pipelines.md](docs/plan/sprint_1_server_infra_and_bash_pipelines.md) — **Sprint 1:** Hạ tầng đa server (`neptune` & `saturn`), tách script bước lẻ & script điều phối 1 lệnh.
  * [docs/plan/sprint_2_atif_parser_metrics_and_diagnostics.md](docs/plan/sprint_2_atif_parser_metrics_and_diagnostics.md) — **Sprint 2:** Trình đọc log ATIF, giao thức nén kết quả đồng bộ qua Git, thống kê `Pass@k`/CI/McNemar & phân loại lỗi `FM1`–`FM6`.
  * [docs/plan/sprint_3_empirical_execution_saturn_neptune.md](docs/plan/sprint_3_empirical_execution_saturn_neptune.md) — **Sprint 3:** Lịch chạy song song Pha 1 trên `neptune` & `saturn` và cổng quyết định chốt Novelty.
  * [docs/plan/sprint_4_modular_agent_novelty_dev.md](docs/plan/sprint_4_modular_agent_novelty_dev.md) — **Sprint 4:** Xây dựng Custom Harbor Agent (`ModularTerminusAgent`) & tinh chỉnh trên tập Dev `tb21_dev30`.
  * [docs/plan/sprint_5_final_ablation_and_paper_package.md](docs/plan/sprint_5_final_ablation_and_paper_package.md) — **Sprint 5:** Đánh giá cuối (`k=5`), Full Ablation Matrix, kiểm chứng đa kiến trúc & xuất bảng biểu LaTeX/PDF cho Paper.

### 2. Báo Cáo Khảo Sát Tài Liệu (`docs/report/`)
* [docs/report/where_are_we_os_llm_agent.md](docs/report/where_are_we_os_llm_agent.md) — Tổng quan thực trạng Open-Source LLM + Agent trên các bộ benchmark 2026 ("Where are we?").
* [docs/report/novelty_directions_enterprise_os_agent.md](docs/report/novelty_directions_enterprise_os_agent.md) — Phân tích bài toán ứng dụng tự host trong doanh nghiệp.
* [docs/report/research_report_os_llm_agent.md](docs/report/research_report_os_llm_agent.md) — Báo cáo khảo sát văn liệu ban đầu.
