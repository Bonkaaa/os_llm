# SPRINT 5 IMPLEMENTATION PLAN: Đánh Giá Cuối (`k=5`), Full Ablation Matrix & Đóng Gói Bài Báo

**Mục tiêu Sprint 5:** Đóng băng mã nguồn phương pháp mới (`git tag v1.0-eval-freeze`), huy động đồng thời cả 2 servers **`neptune` (1x H100)** và **`saturn` (2x NVIDIA 6000)** để chạy đánh giá cuối cùng với **`-k 5` seeds** (chuẩn sai số bảng xếp hạng `tbench.ai`) cho cả **Full Method**, **Ablation Matrix**, và **Cross-Architecture Generalization (MoE + Dense)**, sau đó xuất trọn bộ bảng biểu và kiểm định thống kê cho bản thảo bài báo.

---

## 1. Ma Trận Thực Nghiệm Cuối Cùng (Phân Chia Giữa `neptune` & `saturn`)

Để một bài báo cải tiến Agent vượt qua vòng phản biện khắt khe nhất, bảng kết quả Pha 2 cần chứng minh được **3 điều**:
1. Tăng điểm mạnh và có ý nghĩa thống kê ($p < 0.05$) trên **Unseen Frontier Benchmark (`Terminal-Bench 4.1`, 63 CPU-only tasks)** ở chuẩn `-k 5` runs;
2. Nhất quán trên cả tập **Controlled Benchmark (`Terminal-Bench 2.1`, full 89 tasks)**;
3. Tổng quát hóa tốt trên **cả kiến trúc Sparse MoE lẫn kiến trúc Dense** (không phải chỉ ăn may trên 1 checkpoint duy nhất), và từng thành phần trong bảng **Leave-One-Out Ablation** đều đóng góp giá trị thật.

### 1.1. Hàng Đợi Chạy Trên Server `neptune` (`1x H100` — Phụ trách Backbone MoE `Qwen4-35B-A3B-FP8` & Full Ablation)
Lệnh chạy 1-click: `bash scripts/run_neptune.sh --mode phase2_final`

| Mã Run | Cấu hình Agent | Dataset | Số lượt (`-k`) | Mục đích trong Paper |
| :--- | :--- | :--- | :--- | :--- |
| **F-N1** | `Baseline (terminus-2 / all flags OFF)` | `tb41_cpu` (63 tasks) | **`k=5`** | Mốc Baseline chuẩn 5 seeds trên TB 4.1 |
| **F-N2** | **`Ours (Full Proposed Method)`** | `tb41_cpu` (63 tasks) | **`k=5`** | **Kết quả chính của Paper trên TB 4.1** |
| **F-N3** | `Ablation 1: Ours w/o ContextCompactor` | `tb41_cpu` (63 tasks) | **`k=5`** | Đo đóng góp riêng của nén ngữ cảnh terminal |
| **F-N4** | `Ablation 2: Ours w/o PreExitVerifier` | `tb41_cpu` (63 tasks) | **`k=5`** | Đo đóng góp riêng của cổng tự kiểm chứng thực thi |
| **F-N5** | `Ablation 3: Ours w/o LoopBreaker` | `tb41_cpu` (63 tasks) | **`k=5`** | Đo đóng góp riêng của bộ phá vòng lặp/treo tương tác |
| **F-N6** | *(Nếu dùng Module D)* `Ours w/o AdaptiveThinking` | `tb41_cpu` (63 tasks) | **`k=5`** | Đo đóng góp về hiệu quả token & tránh over-thinking |
| **F-N7** | **`Ours (Full Proposed Method)`** *(so với Baseline k=3/5)* | `tb21_full` (89 tasks) | **`k=3`** | Kết quả đối chứng quy mô 89 bài trên TB 2.1 |

---

### 1.2. Hàng Đợi Chạy Trên Server `saturn` (`2x NVIDIA 6000` — Phụ trách Kiểm Chứng Tổng Quát Hóa Đa Kiến Trúc)
Lệnh chạy 1-click: `bash scripts/run_saturn.sh --mode phase2_final`

| Mã Run | Model Backbone | Cấu hình Agent | Dataset | Số lượt (`-k`) | Mục đích trong Paper |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F-S1** | `Qwen/Qwen3.8-27B` (Dense BF16) | `Baseline (terminus-2)` | `tb41_cpu` (63 tasks) | **`k=5`** | Mốc Baseline chuẩn 5 seeds cho kiến trúc Dense |
| **F-S2** | `Qwen/Qwen3.8-27B` (Dense BF16) | **`Ours (Full Proposed)`** | `tb41_cpu` (63 tasks) | **`k=5`** | **Chứng minh phương pháp hiệu quả mạnh trên cả Dense Model** |
| **F-S3** | `Qwen/Qwen3.8-27B` (Dense BF16) | **`Ours (Full Proposed)`** | `tb21_full` (89 tasks) | **`k=3`** | Đối chứng tổng quát hóa Dense trên TB 2.1 |
| **F-S4** | *(Mở rộng khác họ model)* `GLM-4.5-Air` hoặc `Llama-3.3-70B` | `Baseline` vs. **`Ours`** | `tb41_cpu` (63 tasks) | **`k=3`** | **Chứng minh phương pháp không phụ thuộc riêng họ Qwen (Model-Family Agnostic!)** |

---

## 2. Bộ Bảng Biểu & Kiểm Định Cuối Cùng Xuất Tự Động Cho Bản Thảo Paper

Sau khi `git pull` toàn bộ gói `results/exported/neptune/` và `results/exported/saturn/` của Sprint 5 về máy cá nhân, chạy `python scripts/04_build_paper_artifacts.py --phase all` sẽ sinh đầy đủ bộ tài sản học thuật sau trong `results/summary/paper_ready/`:

1. **Phần 1 của Paper — Empirical Study Findings (Từ dữ liệu Sprint 3):**
   * **Table 1:** Bảng toàn cảnh 6 Mid-to-Large OS LLMs vs. Closed Frontier (`Opus 5.5`, `Gemini 4 Carbon`, `GPT-6.2 Astra`, `Copilot Fusion`) trên TB 4.1 (7 domains) và TB 2.1 (`terminus-2` standardized).
   * **Table 2 & Figure 1–3:** Phân tích *Dense vs. Ultra-Sparse MoE*, *Thinking ON vs. OFF*, *Harness Sensitivity (`terminus-2` vs. `mini-swe-agent`)*, đường cong *Horizon Decay*, và phân bố *6 Failure Modes (`FM1`–`FM6`)*.
2. **Phần 2 của Paper — Proposed Method & Experimental Validation (Từ dữ liệu Sprint 5):**
   * **Table 3 (Main Improvement Table):** So sánh `Baseline` vs. `Ours` trên cả 3 backbones (`Qwen4-35B-A3B` MoE, `Qwen3.8-27B` Dense, và `GLM-4.5-Air`/`Llama-70B`) trên TB 4.1 (`k=5`, báo cáo `Pass@1 ± 95% CI`, `Pass@5`, `Pass^5`, và `$p$-value` kiểm định hoán vị cặp) + TB 2.1.
   * **Table 4 (Leave-One-Out Ablation Table):** Bóc tách chính xác từng module đóng góp bao nhiêu % độ chính xác, tiết kiệm bao nhiêu % token và cắt giảm trực tiếp bao nhiêu % lỗi mục tiêu (`FM1`–`FM5`).
   * **Figure 5 (Before- vs. After-Failure Shift):** Biểu đồ đối chiếu sự triệt tiêu các lỗi `Context Overflow`, `Stagnation Loop`, và `Premature Exit` trước và sau khi áp dụng phương pháp của chúng ta.
   * **Figure 6 (Pareto Frontier — Accuracy vs. Compute/Token Cost):** Chứng minh một mô hình mở tự host trên **1 card GPU 96GB duy nhất** khi gắn cơ chế điều khiển của chúng ta thu hẹp đáng kể khoảng cách với các hệ thống lớn hơn rất nhiều mà chi phí suy luận vẫn cực kỳ tiết kiệm.

---

## 3. Danh Mục Kiểm Tra Hoàn Tất Dự Án (Final Paper & Reproducibility Checklist)

- [ ] **Zero Data Leakage Check:** Xác nhận bằng git history rằng tag `v1.0-eval-freeze` được tạo *trước* khi bất kỳ lượt chạy `F-N2..F-N6` hay `F-S2..F-S4` nào trên `tb41_cpu` diễn ra.
- [ ] **Statistical Rigor Check:** Tất cả tuyên bố cải tiến chính trong Abstract và Conclusion đều đi kèm `Mean ± 95% CI` qua `k=5` seeds và kiểm định ý nghĩa thống kê ($p < 0.05$).
- [ ] **Artifact Packaging:** Toàn bộ code `src/os_llm_agent/`, cấu hình `configs/` và scripts `scripts/` sạch sẽ, có hướng dẫn tái lập 1-click trong `README.md` sẵn sàng đính kèm Supplementary Material / Anonymous GitHub khi nộp bài.
