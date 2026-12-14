# SPRINT 3 IMPLEMENTATION PLAN: Vận Hành Thực Nghiệm Pha 1 Song Song Trên `neptune` & `saturn`

**Mục tiêu Sprint 3:** Thực thi toàn bộ ma trận thực nghiệm Pha 1 (Empirical Study cho **RQ1 – RQ4**) trên hai servers `neptune` (1x H100) và `saturn` (2x NVIDIA 6000) bằng các script 1-click đã xây dựng ở Sprint 1–2, thu thập trọn bộ dữ liệu chẩn đoán để chốt hướng Novelty cho Pha 2.

---

## 1. Bảng Phân Bổ Công Việc Song Song Giữa `neptune` Và `saturn`

Thiết kế phân tải dưới đây đảm bảo **cả hai máy đều không bị tràn VRAM**, tận dụng tối đa phần cứng Hopper `FP8/MXFP4` trên `neptune` và bộ nhớ gộp ~92GB `BF16/AWQ` trên `saturn`, giúp hoàn thành toàn bộ thực nghiệm chỉ trong **~4–5 ngày chạy nền (`tmux`)**:

### 1.1. Hàng Đợi Trên Server `neptune` (`1x H100`, `TP=1` — Lệnh: `bash scripts/run_neptune.sh ...`)

| Thứ tự | Mã Job | Model Checkpoint | Suite Benchmark | Agent Harness | Thinking Mode | Số lượt (`-k`) | Mục tiêu RQ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **N-0** | `smoke` | `Qwen/Qwen4-35B-A3B-FP8` | `tb41_smoke3` (3 tasks) | `terminus-2` | `on` | `k=1` | Nghiệm thu hệ thống (<10 phút) |
| **N-1** | `pilot` | `Qwen/Qwen4-35B-A3B-FP8` | `tb41_cpu` (63 tasks) + `tb21_full` (89 tasks) | `terminus-2` | `on` | `k=1` | Kiểm tra thời gian chạy, phân bố điểm baseline (~21%) & danh sách exclude GPU tasks |
| **N-2** | `main_m1` | `Qwen/Qwen4-35B-A3B-FP8` | `tb41_cpu` + `tb21_full` | `terminus-2` | `on` | `k=3` | RQ1, RQ2 (MoE), RQ3 (Stability), RQ4 |
| **N-3** | `ctrl_m1_agent` | `Qwen/Qwen4-35B-A3B-FP8` | `tb41_cpu` (63 tasks) | **`mini-swe-agent`** | `on` | `k=3` | RQ3: Độ nhạy Harness (`terminus-2` vs `mini-swe-agent`) & so 1:1 với `Qwen4 Max` (45.2%) |
| **N-4** | `main_m4` | `openai/gpt-oss-120b` (MXFP4) | `tb41_cpu` + `tb21_full` | `terminus-2` | `default` | `k=3` | RQ1, RQ3, RQ4 (Đại diện OpenAI open-weight trên H100) |
| **N-5** | `main_m5` | `zai-org/GLM-4.5-Air` (FP8/AWQ) | `tb41_cpu` + `tb21_full` | `terminus-2` | `on` | `k=3` | RQ1, RQ3, RQ4 (Đại diện Hybrid MoE ~106B) |

---

### 1.2. Hàng Đợi Trên Server `saturn` (`2x NVIDIA 6000`, `TP=2` — Lệnh: `bash scripts/run_saturn.sh ...`)

| Thứ tự | Mã Job | Model Checkpoint | Suite Benchmark | Agent Harness | Thinking Mode | Số lượt (`-k`) | Mục tiêu RQ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **S-0** | `smoke` | `Qwen/Qwen3.8-27B` (BF16) | `tb41_smoke3` (3 tasks) | `terminus-2` | `on` | `k=1` | Nghiệm thu `TP=2` trên `saturn` (<12 phút) |
| **S-1** | `pilot` | `Qwen/Qwen3.8-27B` (BF16) | `tb41_cpu` (63 tasks) | `terminus-2` | `on` | `k=1` | Đo tốc độ sinh token `TP=2` & baseline Dense 27B |
| **S-2** | `main_m2_on` | `Qwen/Qwen3.8-27B` (BF16) | `tb41_cpu` + `tb21_full` | `terminus-2` | **`on`** | `k=3` | RQ1, RQ2 (Dense vs. MoE & Thinking ON), RQ3, RQ4 |
| **S-3** | `ctrl_m2_off` | `Qwen/Qwen3.8-27B` (BF16) | `tb41_cpu` + `tb21_full` | `terminus-2` | **`off`** | `k=3` | **RQ2: Đối chứng trực tiếp Thinking ON vs. OFF trên cùng checkpoint** |
| **S-4** | `ctrl_m2_agent` | `Qwen/Qwen3.8-27B` (BF16) | `tb41_cpu` (63 tasks) | **`mini-swe-agent`** | `on` | `k=3` | RQ3: Độ nhạy Harness trên kiến trúc Dense |
| **S-5** | `main_m3` | `Qwen/Qwen3.6-35B-A3B` (BF16) | `tb41_cpu` + `tb21_full` | `terminus-2` | `on` | `k=3` | RQ1, RQ2 (Tiến hóa thế hệ MoE 3.6 $\to$ 4.0) |
| **S-6** | `main_m6` | `Llama-3.3-70B-Instruct` (AWQ-INT4) | `tb41_cpu` + `tb21_full` | `terminus-2` | `default` | `k=3` | RQ1, RQ3, RQ4 (Đại diện hệ sinh thái Meta) |

---

## 2. Quy Trình Thao Tác Bash Từng Bước Trên 2 Servers

### Bước 1: Mở phiên `tmux` bền vững (Chống đứt kết nối SSH qua đêm)
Trên cả `neptune` và `saturn`, luôn chạy bên trong `tmux`:
```bash
tmux new -s os_eval
# (Nếu muốn thoát SSH để máy tự chạy qua đêm: nhấn Ctrl+B rồi nhấn phím D)
# (Hôm sau SSH vào lại: gõ `tmux attach -t os_eval` để xem tiến độ trực tiếp)
```

### Bước 2: Chạy Cổng Kiểm Soát `Pilot` Trước Khi Bấm `Phase 1`
1. Trên `neptune`: `bash scripts/run_neptune.sh --mode pilot`
2. Trên `saturn`: `bash scripts/run_saturn.sh --mode pilot`
3. **Điểm dừng kiểm tra nhanh (Sanity Gate sau Pilot):**
   * Xác nhận không có task nào trong 63 tasks của `tb41_cpu` bị fail do thiếu driver GPU hay lỗi quyền Docker (`status == "harness_error"` phải bằng `0%`). Nếu phát hiện thêm bất kỳ task nào đòi phần cứng đặc thù không tương thích Docker CPU, cập nhật ngay vào `configs/benchmarks/tb41_gpu_excluded.txt` trước khi chạy `k=3`.
   * Xác nhận `Qwen4-35B-A3B` và `Qwen3.8-27B` đạt điểm `Pass@1` hợp lý (quanh vùng 15%–25% trên TB 4.1 và 35%–65% trên TB 2.1).

### Bước 3: Chạy Full Batch `Phase 1` & Đồng Bộ Kết Quả Về Máy Cá Nhân
1. Bấm chạy tự động toàn bộ hàng đợi:
   * Trên `neptune`: `bash scripts/run_neptune.sh --mode phase1`
   * Trên `saturn`: `bash scripts/run_saturn.sh --mode phase1`
2. Khi mỗi máy báo `[PIPELINE COMPLETE]`, đẩy dữ liệu nén về Git:
   ```bash
   # Trên neptune:
   git pull --rebase origin main
   git add results/exported/neptune/
   git commit -m "results(neptune): complete phase1 empirical runs"
   git push origin main

   # Trên saturn:
   git pull --rebase origin main
   git add results/exported/saturn/
   git commit -m "results(saturn): complete phase1 empirical runs"
   git push origin main
   ```
3. Trên máy cá nhân (Windows):
   ```powershell
   git pull origin main
   python scripts/04_build_paper_artifacts.py
   ```

---

## 3. Cổng Quyết Định Chốt Novelty Với Mentor (Decision Gate Cuối Sprint 3)

Sau khi chạy `04_build_paper_artifacts.py` và chấm chéo 30 mẫu trong `human_audit_sheet.md`, sử dụng **Quy tắc Ưu tiên Định lượng** sau để chọn đúng các module sẽ kích hoạt ở Sprint 4:

1. **Kiểm tra `Latent Gap` ($\text{Pass@3} - \text{Pass@1}$) và `FM3 (Premature Exit)`:**
   * Nếu $\Delta_{\text{latent}}(3) \ge 10\%$ và `FM3` chiếm $\ge 20\%$ tổng lỗi $\to$ **Kích hoạt bắt buộc Module `PreExitVerifier`** (cổng tự kiểm chứng thực thi trước khi đóng task).
2. **Kiểm tra `FM1 (Context Overflow/Pollution)` và độ dốc `Horizon Decay` sau lượt 15:**
   * Nếu tỷ lệ giải đúng ở các task dài ($>15$ turns) tụt $>50\%$ so với task ngắn kèm `FM1` cao $\to$ **Kích hoạt bắt buộc Module `ContextCompactor`** (nén log bash thô thành bản ghi trạng thái có cấu trúc).
3. **Kiểm tra `FM2 (Stagnation Loop)` & `FM5 (Interactive Tmux Hang)`:**
   * Nếu `FM2 + FM5` chiếm $\ge 20\%$ tổng lỗi $\to$ **Kích hoạt bắt buộc Module `LoopBreaker`** (phát hiện lặp lệnh / treo interactive prompt và tiêm tín hiệu thoát + đổi giả thuyết).
4. **Kiểm tra chênh lệch `S-2 (Thinking ON)` vs `S-3 (Thinking OFF)` và `FM4 (Over-thinking)`:**
   * Nếu `Thinking ON` thắng ở task khó nhưng thua hoặc tốn gấp $>3\times$ token/timeout ở bước thăm dò đơn giản $\to$ **Kích hoạt Module `AdaptiveThinkingController`** (chỉ bật Thinking ở lượt lập kế hoạch đầu và khi lệnh trả về lỗi).

---

## 4. Tiêu Chí Nghiệm Thu Sprint 3 (Definition of Done)

- [ ] Đủ 100% file kết quả nén trong `results/exported/neptune/` và `results/exported/saturn/` cho toàn bộ 6 models (`N-2..N-5` và `S-2..S-6`), tỷ lệ lỗi hạ tầng `harness_error == 0%`.
- [ ] Sinh xong 3 bảng LaTeX (`table1`, `table2`, `table3`) và 4 biểu đồ PDF (`fig1`–`fig4`) cho Phần Empirical của bài báo.
- [ ] Hoàn thành kiểm chứng thủ công 30 mẫu lỗi (Cohen's $\kappa \ge 0.80$).
- [ ] Chốt văn bản 1 trang với Mentor Mạnh về tổ hợp Module cải tiến (2–3 modules chủ lực) sẽ code trong Sprint 4.
