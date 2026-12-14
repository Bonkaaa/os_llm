# SPRINT 2 IMPLEMENTATION PLAN: Engine Phân Tích ATIF, Đồng Bộ Đa Server & Chẩn Đoán Lỗi (`FM1`–`FM6`)

**Mục tiêu Sprint 2:** Xây dựng trọn bộ engine xử lý dữ liệu và thống kê khoa học (`src/os_llm_agent/analysis/`) để:
1. Trích xuất và nén log **ATIF (`agent/trajectory.json`)** nặng hàng chục GB trên từng server (`neptune` và `saturn`) thành các gói dữ liệu siêu nhẹ (`results/exported/<server>/*.jsonl.gz`, `< 10 MB`) có thể đồng bộ trực tiếp qua Git.
2. Gộp dữ liệu từ cả 2 servers lại thành một nguồn duy nhất và tự động tính toán mọi chỉ số thống kê, phân loại 6 lỗi gốc rễ (`FM1`–`FM6`), xuất bảng LaTeX và biểu đồ PDF cho **RQ1 – RQ4**.

---

## 1. Giải Quyết Bài Toán Đồng Bộ Dữ Liệu Giữa `neptune`, `saturn` Và Máy Cá Nhân

Trên thực tế, thư mục `jobs/` của Harbor chứa rất nhiều log container thô có thể nặng nhiều GB, không thể đẩy nguyên xi lên Git. Để bạn không phải tốn công `scp`/`rsync` thủ công từ 2 servers khác nhau, ta thiết kế **Giao thức Xuất Gọn (Compact Export Protocol)** chạy tự động ở bước `05_export_sync.sh`:

* Mỗi khi một job Harbor hoàn tất trên `neptune` hoặc `saturn`, module `exporter.py` đọc thư mục `jobs/<run_id>/` và trích xuất ra **2 file nén siêu gọn** lưu tại `results/exported/<server_name>/<run_id>/`:
  1. **`trials.jsonl.gz`** *(1 dòng / 1 lượt thi của 1 task)*:
     `run_id`, `server`, `dataset`, `task_id`, `domain`, `model_key`, `hf_repo`, `agent`, `thinking_mode`, `trial_idx`, `resolved` (`bool`), `reward` (`float`), `status`, `duration_sec`, `n_turns`, `prompt_tokens`, `completion_tokens`, `thinking_tokens`, `max_turn_prompt_tokens`, `failure_mode` (`FM1..FM6` hoặc `NONE`), `verifier_error_snippet`.
  2. **`steps_digest.jsonl.gz`** *(1 dòng / 1 bước hành động trong ATIF trajectory — đã lược bỏ phần giữa của các cục text output dài >1.000 ký tự, chỉ giữ metadata độ dài + 300 ký tự đầu/cuối + lệnh shell)*:
     `run_id`, `task_id`, `trial_idx`, `step_idx`, `thought_chars`, `thought_est_tokens`, `command_text`, `obs_chars`, `obs_est_tokens`, `exit_code_hint`, `is_timeout`, `is_exit_action`.
* **Dung lượng:** Toàn bộ 6 models $\times$ 3 seeds $\times$ (63 + 89 tasks) sau khi nén `.jsonl.gz` chỉ nặng khoảng **3 – 8 MB**! Bạn đẩy thẳng qua `git push` từ `saturn` và `neptune`, rồi `git pull` về máy Windows phân tích cực nhanh.

---

## 2. Đặc Tả Chi Tiết Các File Mã Nguồn Trong `src/os_llm_agent/analysis/`

### 2.1. `atif_parser.py` — Trình Đọc Log Harbor & Chuẩn ATIF
* **Input:** Đường dẫn tới một thư mục job `jobs/<run_id>/` kèm `run_manifest.json`.
* **Xử lý chống lỗi (Fault-Tolerant Parsing):**
  * Quét tất cả thư mục con `<trial_id>/`. Nếu một trial bị crash giữa chừng thiếu `trajectory.json`, vẫn ghi nhận trial đó từ `result.json` / `trial.log` với cờ `status="harness_error"` thay vì làm sập cả trình phân tích.
  * Tách riêng phần suy nghĩ nội tâm (`<think>...</think>` hoặc trường `reasoning_content` trong ATIF message) khỏi phần hành động điều khiển (`tmux` keystrokes / bash block) để đo chính xác tỷ lệ token suy luận trên mỗi bước.
  * Ánh xạ từng `task_id` của Terminal-Bench 4.1 vào đúng **1 trong 7 miền kỹ thuật** (*Software, Science, Machine Learning, Operations, Security, Hardware, Media*) thông qua bảng tra metadata task (`configs/benchmarks/tb41_task_domains.yaml` tự động trích từ dataset card của Harbor).

### 2.2. `metrics.py` — Thống Kê Chuẩn Hội Nghị Hạng A
Cài đặt chính xác các công thức toán học sau:
1. **Unbiased `Pass@k` Estimator (Chen et al.):**
   Với mỗi task có $n$ lần chạy thử (ví dụ $n=3$ ở Pha 1, $n=5$ ở Pha 2) và $c$ lần pass:
   $$\text{Pass@}k = \mathbb{E}_{\text{tasks}}\left[1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}\right]$$
   *(Tránh tuyệt đối việc lấy `max` ngây thơ khi so sánh các lượt chạy có $n > k$).*
2. **Consistency Metric `Pass^k` ($\tau$-bench / CAR-bench formulation):**
   $$\text{Pass}^k = \mathbb{E}_{\text{tasks}}\left[\frac{\binom{c}{k}}{\binom{n}{k}}\right] \quad (\text{khi } k=n \text{ chính là tỷ lệ task đạt } c = n)$$
   Đo xác suất cả $k$ lần triển khai độc lập đều thành công 100%.
3. **Latent Capability Gap:**
   $$\Delta_{\text{latent}}(k) = \text{Pass@}k - \text{Pass@}1$$
   Chỉ số chứng minh model đã có đủ kiến thức nền nhưng thất bại do cơ chế điều khiển vòng lặp Agent.
4. **Khoảng Tin Cậy & Kiểm Định Ý Nghĩa Thống Kê:**
   * **Task-Clustered Bootstrap 95% CI (10.000 resamples):** Lấy mẫu lại theo đơn vị `task_id` (giữ nguyên toàn bộ $n$ trials của mỗi task được chọn) để khớp chuẩn sai số trên `tbench.ai`.
   * **Exact Paired Permutation Test (10.000 permutations) & McNemar Test:** So sánh cặp trên cùng 63 tasks giữa Cấu hình A và Cấu hình B, trả về $p$-value chính xác cho các bảng Ablation.

### 2.3. `failure_taxonomy.py` — Cây Phân Loại Tự Động 6 Chế Độ Lỗi (`FM1`–`FM6`)
Áp dụng theo thứ tự ưu tiên rõ ràng (Waterfall / Multi-label tagging với 1 nhãn `primary_failure_mode` duy nhất cho mỗi trial thất bại để tổng bằng 100%):

| Thứ tự kiểm tra | Mã lỗi | Điều kiện phát hiện định lượng (Deterministic Rules) |
| :--- | :--- | :--- |
| **1** | **`FM1_CONTEXT_OVERFLOW`** | Lỗi API báo vượt `max_model_len`, **hoặc** `max_turn_prompt_tokens >= 0.92 * max_model_len`, **hoặc** có $\ge 1$ bước lệnh shell đổ ra $> 30.000$ ký tự log thô làm gãy cấu trúc phản hồi ở các lượt kế tiếp. |
| **2** | **`FM4_OVERTHINKING_STARVATION`** | Trial bị hết giờ (`timeout` / chạm `max_iterations`) trong đó tổng `thinking_tokens` chiếm $\ge 75\%$ tổng output tokens **và** tổng số lệnh thực thi môi trường thực tế $\le 6$ lệnh. |
| **3** | **`FM5_INTERACTIVE_HANG_OR_ENV_BREAK`** | Xuất hiện $\ge 2$ bước liên tiếp bị command timeout do gọi trình tương tác toàn màn hình/chờ stdin (`vim`, `nano`, `less`, `more`, `top`, `gdb`, prompt `[Y/n]`) trong `tmux`, hoặc xóa/làm hỏng thư mục test gốc khiến verifier báo lỗi hạ tầng. |
| **4** | **`FM2_ACTION_STAGNATION_LOOP`** | Tồn tại cửa sổ trượt 4 bước liên tiếp có ít nhất 3 lệnh chuẩn hóa đạt độ tương đồng chuỗi (Normalized Levenshtein / Token Jaccard) $\ge 0.85$ và đều nhận về thông báo lỗi giống nhau. |
| **5** | **`FM3_PREMATURE_UNVERIFIED_EXIT`** | Agent chủ động gọi tín hiệu kết thúc (`task_complete`) nhưng: (a) bước ngay trước đó trả về lỗi (`Traceback`, `Error:`, `command not found`, non-zero exit), **hoặc** (b) trong 3 bước cuối không có bất kỳ lệnh kiểm tra/chạy test/đọc file output nào trước khi đóng task. |
| **6** | **`FM6_DOMAIN_EXECUTION_DEFICIT`** | Không vi phạm `FM1`–`FM5`: Agent thao tác hợp lệ, có kiểm tra đầu ra và chủ động đóng task sạch sẽ, nhưng giải pháp kỹ thuật sai logic chuyên môn nên trượt unit-test của `verifier/test-stdout.txt`. |

* **Công cụ Kiểm Chứng Thủ Công (`export-human-audit`):** Tự động lấy mẫu phân tầng 30 ca thất bại (5 ca mỗi nhóm `FM1`–`FM6`) xuất ra file Markdown dễ đọc `results/summary/human_audit_sheet.md` để bạn chấm chéo bằng mắt trong 20 phút, tính hệ số đồng thuận Cohen's $\kappa$ đưa vào mục Methodology của bài báo.

### 2.4. `tables.py`, `plots.py` & Script Tổng Hợp `scripts/04_build_paper_artifacts.py`
Chạy trên máy cá nhân (Windows) hoặc bất kỳ server nào bằng 1 lệnh `python scripts/04_build_paper_artifacts.py`:
* Quét tự động cả hai thư mục `results/exported/neptune/` và `results/exported/saturn/`, ghép với `configs/baselines/official_leaderboard.yaml`.
* Xuất ra `results/summary/`:
  * `table1_overall_and_domains.tex` (& `.md`): So sánh 6 OS LLMs với Closed Frontier trên TB 4.1 & TB 2.1.
  * `table2_architecture_and_thinking.tex`: Dense vs. MoE & Thinking ON vs. OFF & `terminus-2` vs. `mini-swe-agent`.
  * `table3_stability_latent_gap.tex`: `Pass@1`, `Pass@3`, `Pass^3`, `Latent Gap`.
  * `fig1_domain_gap.pdf`: Biểu đồ cột nhóm hiệu năng qua 7 miền kỹ thuật.
  * `fig2_horizon_decay.pdf`: Đường cong tỷ lệ thành công theo độ dài số bước tương tác.
  * `fig3_failure_modes_stacked.pdf`: Biểu đồ cột chồng tỷ trọng `FM1`–`FM6` của từng mô hình.
  * `fig4_thinking_token_pareto.pdf`: Đồ thị phân tán Token Cost vs. Resolution Rate.

---

## 3. Kế Hoạch Kiểm Thử & Tiêu Chí Nghiệm Thu Sprint 2 (Definition of Done)

1. **Bộ Unit Tests Toàn Diện (`tests/`):**
   * `tests/test_metrics.py`: Kiểm tra công thức `Pass@1`, `Pass@3`, `Pass^3` trên các trường hợp biên ($c=0$, $c=n$, $n=5, k=3$) đảm bảo sai số $< 10^{-9}$ so với tính tay.
   * `tests/test_failure_taxonomy.py`: Tạo 6 mock ATIF trajectories đại diện cho từng lỗi `FM1`–`FM6` và xác nhận bộ phân loại gắn đúng 6/6 nhãn.
   * `tests/test_cross_server_merge.py`: Giả lập 1 gói export trong `results/exported/neptune/` và 1 gói trong `results/exported/saturn/`, chạy `04_build_paper_artifacts.py` xác nhận gộp mượt mà và sinh đủ 3 bảng LaTeX + 4 file PDF không văng lỗi.
2. **Tích hợp vào Bash Pipeline:** Bước `scripts/steps/05_export_sync.sh` gọi thành công `exporter.py` ngay sau lượt chạy `smoke` của Sprint 1.
