# SPRINT 4 IMPLEMENTATION PLAN: Xây Dựng Custom Modular Agent (`BaseAgent`) & Tinh Chỉnh Novelty

**Mục tiêu Sprint 4:** Hiện thực hóa kiến trúc Agent cải tiến **không cần Distillation (`ModularTerminusAgent`)** dưới dạng plugin chuẩn của `Harbor` (`src/os_llm_agent/agents/`), cho phép bật/tắt độc lập từng mô-đun giải quyết các điểm gãy thực nghiệm của Sprint 3, và tinh chỉnh nhanh trên tập Dev (`tb21_dev30` — 30 bài phân tầng của Terminal-Bench 2.1).

---

## 1. Kiến Trúc Tích Hợp Vào `Harbor` Mà Không Sửa Mã Nguồn Gốc Của Benchmark

Thay vì fork và sửa nát mã nguồn của thư viện `harbor` (rất dễ sai lệch chuẩn chấm điểm và khó bảo trì), ta sử dụng cơ chế nạp Agent chính thức của Harbor qua đường dẫn module Python:

```bash
PYTHONPATH=src harbor run \
  -d terminal-bench/terminal-bench-2-1 \
  -e docker \
  -a os_llm_agent.agents.modular_terminus:ModularTerminusAgent \
  --agent-kwarg use_compactor=true \
  --agent-kwarg use_loop_breaker=true \
  --agent-kwarg use_exit_verifier=true \
  --agent-kwarg use_adaptive_thinking=false \
  -m openai/Qwen/Qwen4-35B-A3B-FP8
```

**Ưu điểm tuyệt đối:**
* Khi đặt cả 4 cờ `use_*=false`, `ModularTerminusAgent` hoạt động **giống hệt 100% `terminus-2` gốc** (Baseline kiểm soát).
* Mọi dòng trong bảng **Ablation Study** chỉ khác nhau đúng 1 cờ boolean truyền từ script Bash — không bao giờ có lỗi sai khác môi trường giữa Baseline và Proposed Method!
* Vẫn ghi xuất file `agent/trajectory.json` đúng chuẩn **ATIF**, nên toàn bộ công cụ phân tích của Sprint 2 dùng lại được ngay lập tức.

---

## 2. Đặc Tả Kỹ Thuật 4 Mô-Đun Cải Tiến (`src/os_llm_agent/agents/`)

### 2.1. `modular_terminus.py` — Khung Điều Phối Vòng Lặp Trung Tâm
Kế thừa từ `Terminus-2` / `harbor.agents.base.BaseAgent`, chèn 4 hook sạch vào vòng lặp tương tác `tmux` tại mỗi bước $t$:
1. **`post_observation_hook(raw_terminal_output, cmd_history)`** $\to$ gọi `ContextCompactor` & `LoopBreaker`.
2. **`pre_model_call_hook(turn_state)`** $\to$ gọi `AdaptiveThinkingController` để thiết lập `extra_body` (`enable_thinking`) và `temperature` cho lượt gọi API hiện tại.
3. **`pre_exit_hook(proposed_completion, env)`** $\to$ gọi `PreExitVerifier` trước khi chấp nhận kết thúc bài thi.

---

### 2.2. Module A: `context_compactor.py` (Khắc phục `FM1: Context Pollution & Horizon Decay`)
* **Vấn đề thực tế trên Terminal:** Khi OS LLM chạy `cat`, `find`, `pytest`, `make`, `pip install` hoặc `git log`, màn hình terminal đổ ra hàng nghìn dòng log rác chiếm hết 20K–40K tokens, đẩy yêu cầu gốc của đề bài và các phát hiện quan trọng trước đó vào vùng "mù chú ý" (*lost-in-the-middle*).
* **Cơ chế hoạt động (Deterministic + Zero-Extra-LLM-Call hoặc Lightweight Self-Summary):**
  1. **Head-Tail-Error Slicing cho Raw Output đơn lẻ:** Nếu output của 1 bước vượt ngưỡng `MAX_OBS_CHARS` (mặc định `6.000` ký tự): giữ nguyên `1.500` ký tự đầu + các dòng khớp regex thông báo lỗi quan trọng (`error:`, `exception`, `traceback`, `failed`, `fatal`, `warning:`) kèm $\pm 3$ dòng ngữ cảnh + `2.500` ký tự cuối, ghi rõ số dòng đã ẩn và gợi ý dùng `grep`/`sed -n` nếu cần xem chi tiết vùng giữa.
  2. **Periodic Working-State Pinning (mỗi $K=8$ lượt hoặc khi context vượt 50% `max_model_len`):** Gom các lượt tương tác cũ $(1 \dots t-4)$ thành một khối **`[PINNED WORKING STATE]`** ngắn gọn (<500 tokens) gồm: *(i) Yêu cầu gốc nguyên văn của đề bài (không bao giờ bị cắt!)*, *(ii) Danh sách file đã sửa đổi*, *(iii) Các lệnh đã thất bại cần tránh*, và giữ nguyên văn 4 lượt gần nhất.

---

### 2.3. Module B: `loop_breaker.py` (Khắc phục `FM2: Stagnation` & `FM5: Interactive Tmux Hang`)
* **Cơ chế 1 — Anti-Interactive-Hang Guard:**
  * Phát hiện khi màn hình `tmux` đang bị kẹt trong trình tương tác toàn màn hình hoặc chờ stdin (`vim`, `less`, `(gdb)`, `More?`, `[Y/n]`, tiến trình treo không trả về shell prompt sau timeout).
  * Tự động gửi chuỗi phím cứu hộ (`Ctrl+C` hoặc `q` / `:q!`) để thu hồi shell prompt sạch, đồng thời chèn thông báo hệ thống nhắc model dùng chế độ non-interactive (`DEBIAN_FRONTEND=noninteractive apt-get -y`, `cat`/`python -c` để sửa file thay vì mở `vim`).
* **Cơ chế 2 — Stagnation Detection & Hypothesis Reset:**
  * Tính độ tương đồng chuẩn hóa của lệnh vừa chạy với 3 lượt trước. Nếu phát hiện lặp $\ge 2$ lần cùng một lệnh lỗi mà không có thay đổi trạng thái file nào, tiêm một khối **`[SYSTEM INTERVENTION: LOOP DETECTED]`** bắt buộc model ở lượt tiếp theo phải: *(1) Nêu rõ vì sao hướng vừa rồi sai*, và *(2) Chạy một lệnh chẩn đoán trạng thái mới (`ls`, `env`, đọc mã nguồn/log) thay vì gọi lại lệnh cũ*.

---

### 2.4. Module C: `pre_exit_verifier.py` (Khắc phục `FM3: Premature Exit` & Khai mở `Latent Gap`)
* **Vấn đề thực tế:** Rất nhiều ca OS LLM đã sửa gần đúng 90% bài toán (ví dụ viết xong script hoặc cấu hình xong service), nhưng quên khởi động lại service, quên kiểm tra quyền thực thi (`chmod +x`), quên đường dẫn file output chính xác như đề bài yêu cầu, đã vội vã báo `task_complete` $\to$ trượt bài test một cách đáng tiếc!
* **Cơ chế 1-Turn Execution-Grounded Gate (Tối đa kích hoạt 1–2 lần mỗi trial để không lặp vô tận):**
  * Khi model phát tín hiệu muốn đóng task (`is_task_complete == True`):
  * Module chặn tín hiệu thoát lại **1 lần**, trích xuất các ràng buộc kiểm chứng từ `instruction` ban đầu (đường dẫn file yêu cầu, cổng mạng, định dạng output, trạng thái git sạch) và yêu cầu model **thực thi ít nhất 1 lệnh bash kiểm chứng trực tiếp kết quả cuối cùng** (ví dụ kiểm tra file tồn tại, không rỗng, đúng format, chạy thử test cục bộ).
  * Nếu lệnh kiểm chứng trả về `exit_code == 0` và model xác nhận khớp 100% đề bài $\to$ cho phép đóng task. Nếu phát hiện thiếu sót $\to$ model tự sửa ngay trong vòng lặp và cứu sống bài thi!

---

### 2.5. Module D: `adaptive_thinking.py` (Khắc phục `FM4: Over-Thinking` trên Hybrid Models)
* **Cơ chế Điều Tiết Theo Sự Kiện (Event-Driven Thinking Budget):**
  * **Bật `enable_thinking = True` (Deep Reasoning):** Tại **Lượt 1** (phân tích đề bài & lập kế hoạch tổng thể), khi lệnh bash vừa chạy trả về lỗi bất ngờ / test fail (**Error Recovery Mode**), và tại lượt **Pre-Exit Verification**.
  * **Tắt `enable_thinking = False` (Fast Execution):** Tại các lượt thao tác khám phá thường quy nối tiếp thành công (`ls`, `cd`, đọc nội dung file, kiểm tra phiên bản gói).
  * *Hiệu quả kép:* Cắt giảm 35%–55% lượng thinking tokens dư thừa, tăng số lượt tương tác thực tế thực hiện được trong cùng khung thời gian timeout!

---

## 3. Quy Trình Thử Nghiệm & Tinh Chỉnh Trên Tập Dev (Chống Overfitting Tuyệt Đối)

1. **Quy tắc "Cấm Đụng Tập Test 4.1":** Trong suốt quá trình viết code và chỉnh ngưỡng tham số của Sprint 4 (như `MAX_OBS_CHARS`, ngưỡng tương đồng loop, prompt của `PreExitVerifier`), **chỉ được phép chạy và xem log trên tập `tb21_dev30`** (30 bài lấy mẫu phân tầng từ Terminal-Bench 2.1). Tuyệt đối không mở log hay tối ưu mẹo cho 63 bài của Terminal-Bench 4.1!
2. **Script Bash Chạy Dev Nhanh Trên `neptune` (`1x H100`):**
   Thêm chế độ `--mode dev` vào `scripts/run_neptune.sh`:
   ```bash
   # Trên server neptune (chạy 30 bài Dev trên Qwen4-35B-A3B-FP8 chỉ mất ~35–45 phút!):
   git pull origin main
   bash scripts/run_neptune.sh --mode dev --agent-preset full_proposed
   ```
3. **So sánh 4 Presets ngay trên `tb21_dev30` (`k=2` hoặc `k=3`):**
   * `baseline`: Tất cả cờ `false`.
   * `compactor_only`, `verifier_only`, `loop_breaker_only`, `adaptive_thinking_only`.
   * `full_proposed`: Tổ hợp các module mang lại mức tăng điểm thực sự và phối hợp ăn ý nhất.

---

## 4. Tiêu Chí Nghiệm Thu Sprint 4 (Definition of Done)

- [ ] Unit tests cho cả 4 modules (`tests/test_context_compactor.py`, `tests/test_loop_breaker.py`, `tests/test_pre_exit_verifier.py`, `tests/test_adaptive_thinking.py`) pass 100% trên máy Windows.
- [ ] Khi đặt tất cả cờ `false`, `ModularTerminusAgent` tái lập điểm khớp với `terminus-2` gốc trên `tb21_dev30` (sai lệch trong biên độ ngẫu nhiên).
- [ ] Cấu hình `full_proposed` cải thiện độ chính xác trên `tb21_dev30` ít nhất **+6% đến +12% điểm tuyệt đối** so với baseline trên `Qwen4-35B-A3B-FP8`, đồng thời giảm rõ rệt tỷ lệ lỗi mục tiêu (`FM1/FM2/FM3/FM4`).
- [ ] Khóa cứng toàn bộ hyperparameters và prompts trước khi chuyển sang Sprint 5.
