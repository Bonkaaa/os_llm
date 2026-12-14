# Kế Hoạch Empirical Study: Đánh Giá Năng Lực Tổng Quát Của Mid-to-Large Open-Source LLMs Trong Hệ Thống Agent

**Ngày lập:** 07/12/2026  
**Định hướng từ Mentor:**
1. Đánh giá **overall agentic capability** của các **Open-Source LLM cỡ lớn vừa phải** (không lấy model quá nhỏ 1B–8B, cũng không lấy model khổng lồ 400B–671B vượt quá khả năng hạ tầng).
2. Chạy trên **các bộ benchmark chuẩn mà Closed Frontier LLMs (Claude, GPT, Gemini) thường công bố số liệu**, nhằm **tận dụng trực tiếp số liệu official của họ để đối chiếu** mà không tốn chi phí chạy lại API thương mại.
3. Từ kết quả thực nghiệm (dự kiến bộc lộ khoảng cách rõ rệt và các điểm gãy cụ thể), tìm ra **hướng cải tiến có tính mới (novelty) ngoài lối mòn Distillation truyền thống**.

---

## 1. Nguyên Tắc Sống Còn Khi Thiết Kế Thực Nghiệm ("So Với Số Report Của Closed LLM")

Nếu lấy điểm SWE-bench hay Terminal-Bench trong Model Card của Claude/GPT ra so với điểm mình tự chạy trên OS LLM, **cạm bẫy lớn nhất khiến Reviewer bắt bẻ** là: *"Họ chạy bằng Agent Scaffold nội bộ tối ưu riêng, còn bạn chạy bằng Agent khác — làm sao biết điểm thấp là do OS LLM yếu hay do Agent yếu?"* (đã được chứng minh trong `arXiv:2602.22953` và `arXiv:2605.21404`: đổi scaffold có thể làm lệch 12+ điểm %).

**Giải pháp chuẩn khoa học & tốn \$0 tiền API Closed LLM:**
Chỉ chọn các cặp **(Benchmark + Standardized Reference Agent)** mà bảng xếp hạng chính thức **đã công bố sẵn điểm của Closed Frontier LLMs dưới chính xác cùng một Agent Harness mã nguồn mở đó**, và sử dụng **100% bộ chấm điểm xác định (Docker Unit-Test / AST / State Check — không tốn tiền thuê LLM-as-a-Judge)**.

---

## 2. Quyết Định 1: Chọn Bộ Benchmark Nào? (Bộ 3 + 1 Phủ Toàn Diện Năng Lực Agent)

Để đánh giá **Overall Agentic Capability** chứ không bó hẹp vào một bài toán đơn lẻ, tổ hợp **3 benchmark cốt lõi (100% miễn phí chấm điểm)** + **1 benchmark mở rộng** sau đây bao phủ trọn vẹn 4 kỹ năng nền tảng của mọi Agent hiện đại (*Code Engineering*, *System/CLI Execution*, *Multi-turn Function Calling*, và *Multi-App Interactive Reasoning*):

### Benchmark 1: **SWE-bench Verified — Track "Bash-Only"** (Kỹ năng Software Engineering & Sửa lỗi Repo lớn)
* **Vì sao chọn:** Là benchmark số 1 luôn xuất hiện đầu tiên trong mọi Model Card của OpenAI, Anthropic, Google. Đặc biệt, track **Bash-Only** khóa cứng một agent tối giản duy nhất cho mọi model nên so sánh cực kỳ công bằng.
* **Số liệu Closed LLM có sẵn để đối chiếu trực tiếp (trên `mini-SWE-agent v2.0.0`):**
  * `Claude Opus 4.5 / 4.6`: **75.6% – 76.8%**
  * `Gemini 3 Flash / Pro`: **75.8%** (Flash) / **69.6%** (Pro)
  * `GPT-5.2`: **72.8%**
  * `Claude Sonnet 4.5`: **71.4%**
* **Quy mô & Cách chạy tiết kiệm compute:** Full bộ là **500 tasks**. Ở pha Pilot (Tuần 1), có thể lấy mẫu phân tầng (*stratified subset* 100 tasks theo độ khó/repo) để test nhanh, sau đó chạy full 500 tasks cho các model chốt vào bảng chính của paper. Chấm điểm 100% bằng Docker unit test local.

### Benchmark 2: **Terminal-Bench 2.0** (Kỹ năng Điều khiển Hệ điều hành, CLI, SysAdmin, ML/Data Ops)
* **Vì sao chọn:** Chỉ có **89 tasks** nhưng cực kỳ thực tế và khó (cài server, debug hệ thống, xử lý dữ liệu, bảo mật, git), được cả Claude, GPT, Gemini đưa vào báo cáo năng lực Agent năm 2026. Vì chỉ có 89 tasks nên **thời gian chạy rất nhanh**, ít tốn GPU giờ mà phân hóa năng lực rõ rệt.
* **Số liệu Closed LLM có sẵn để đối chiếu (`tbench.ai`):** Bảng xếp hạng chính thức công bố điểm theo từng cặp `(Model + Agent)`, trong đó có sẵn điểm của các dòng GPT, Claude, Gemini chạy dưới reference harness **`Terminus-2`** (vùng điểm frontier ~50%–74%+ tùy cấu hình). Chấm điểm 100% bằng kiểm tra trạng thái Docker container.

### Benchmark 3: **BFCL V4 — Multi-Turn & Agentic Track** (Kỹ năng Gọi Hàm, Quản lý Trạng thái & Lập kế hoạch Tool)
* **Vì sao chọn:** Chuẩn vàng công nghiệp của UC Berkeley cho Function Calling & Tool Use. Bản V4 đánh giá toàn diện multi-turn state tracking, multi-hop agentic tool calls và phát hiện khi nào không có tool phù hợp (*irrelevance detection*).
* **Số liệu Closed LLM có sẵn để đối chiếu (Official BFCL V4 Leaderboard):**
  * `Claude Sonnet 4.5 / 4.6`: **~73.2%** overall
  * `Gemini 3 Pro`: **~68.1%** overall
  * `GPT-5 Mini` (và các bản GPT-5.x trên bảng live): **~55.5%+**
* **Điểm cộng lớn:** Chấm tự động bằng AST & State Simulator (**\$0 phí API**), và có thể chạy chồng thêm bộ phân tích replay `CAREFUL-Bench` (`arXiv:2611.02978`) hoàn toàn miễn phí trên cùng file log để bóc tách sâu các lỗi ngầm (bước thừa, ghi lặp, gọi hàm phá hủy).

### Benchmark 4 (Mở rộng để đo tính tổng quát đa ứng dụng): **AppWorld** (thông qua **Exgentic Leaderboard**)
* **Vì sao chọn:** Nếu muốn kiểm chứng thêm tác vụ văn phòng/đa ứng dụng (9 apps, 457 APIs như Gmail, Amazon, Spotify...), framework **Exgentic** (`arXiv:2602.22953`, GitHub: `Exgentic/exgentic`) **đã chạy sẵn và công bố điểm** của `Claude Opus 4.5` (**68%** trên AppWorld; **61.0%–72.7%** trung bình 6 benchmarks), `Gemini Pro 3` (**55.7%–62.2%**), và `GPT 5.2` (**46.3%** trên ReAct+Shortlist).
* **Lưu ý vì sao KHÔNG ưu tiên $\tau^2$-bench ở ngay pha đầu:** Mặc dù $\tau^2$-bench rất nổi tiếng, nó bắt buộc phải gọi một LLM đóng vai *User Simulator* ở mỗi lượt hội thoại (mặc định dùng GPT thương mại $\to$ tốn tiền API; nếu thay bằng OS LLM local làm simulator thì không còn so ngang 1:1 với con số official của Closed LLM được nữa). Do đó, bộ 3 (**SWE-bench Bash-Only + Terminal-Bench 2.0 + BFCL V4**) + **AppWorld** là lựa chọn thông minh và kinh tế nhất.

---

## 3. Quyết Định 2: Chọn Agent (Scaffold / Harness) Nào?

Trong một Empirical Study cấp độ hội nghị tốt, **không nên chỉ chạy 1 kiểu Agent duy nhất**, vì Reviewer sẽ hỏi: *"Nhỡ OS LLM kém JSON tool-calling nhưng lại giỏi viết Bash/Python code để hành động thì sao?"*

Cách thiết kế khôn ngoan nhất là chia làm **2 tầng**:

### Tầng A — Reference Harnesses Cố Định (Để so 1:1 với bảng điểm Closed LLM)
Giữ nguyên 100% prompt và cấu hình mặc định của từng benchmark:
1. **`mini-SWE-agent` (`SWE-agent/mini-swe-agent`, v2.0.0):** ~100 dòng Python, giao tiếp thuần qua Bash. Dùng cho **SWE-bench Verified**.
2. **`Harbor` + `Terminus-2` (`harbor-framework/harbor`):** Reference CLI agent chuẩn của **Terminal-Bench 2.0**.
3. **`Gorilla BFCL Eval Harness` (`ShishirPatil/gorilla`):** Reference function-calling loop chuẩn của **BFCL V4**.

### Tầng B — Controlled Paradigm Comparison (Để tìm nguyên nhân sâu xa & kiếm Novelty!)
Trên một tập con tiêu chuẩn (ví dụ thông qua unified harness **`Exgentic`** [`Exgentic/exgentic`] hoặc **`smolagents`** trên `AppWorld` + `Terminal-Bench`), so sánh **cùng một OS LLM** khi đổi giữa **3 cơ chế hành động (Action Paradigms)**:
1. **Structured JSON Tool-Calling Agent** (gọi hàm qua JSON schema truyền thống).
2. **CodeAct / Programmatic Agent** (viết đoạn script Python/Bash ngắn để chuỗi hóa nhiều hành động trong 1 lượt — kiểu `smolagents CodeAgent`).
3. **Minimal CLI / ReAct Loop** (tương tác từng bước với terminal feedback).

$\Rightarrow$ *Giá trị khoa học:* Phép so sánh chéo này kiểm chứng trực tiếp hiện tượng **"Generality Sinks"** (`arXiv:2602.22953`) trên nhóm Mid-Large OS LLM — xem chúng yếu ở bản thân khả năng suy luận hay yếu ở khả năng tương thích giao thức Agent!

---

## 4. Quyết Định 3: Chọn Dàn "Mid-to-Large Open-Source LLMs" Nào?

Theo đúng tiêu chí *"lớn vừa phải, không nhỏ (bỏ qua $\le$ 8B), không quá khổng lồ (bỏ qua 400B–671B)"*, phân khúc **27B – 120B tổng tham số (với 3B – 70B tham số kích hoạt)** là "điểm ngọt" lý tưởng: tất cả đều host được bằng **`vLLM` hoặc `SGLang`** trên **1 đến 2 card 80GB (A100/H100)** (hoặc cụm 2–4 card 24GB/48GB, hoặc thuê lẻ theo giờ cực rẻ trên cloud GPU / OpenRouter khi cần chạy batch).

Đề xuất ma trận **5–6 mô hình đại diện** cho các kiến trúc hiện đại nhất 2026:

| Nhóm kiến trúc | Model Checkpoint (Hugging Face) | Quy mô tham số | Lý do đưa vào Empirical Study |
| :--- | :--- | :--- | :--- |
| **1. Dense Mid-Large (Chuẩn cơ sở)** | `Qwen/Qwen3-32B` *(hoặc `Qwen/Qwen3.5-27B`)* | 32B Dense (32B active) | Hỗ trợ bật/tắt **Thinking vs. Non-Thinking** ngay trên cùng 1 model $\to$ biến kiểm soát hoàn hảo để đo tác động của test-time reasoning lên Agent! |
| **2. Sparse MoE Cỡ Vừa** | `Qwen/Qwen3-30B-A3B` *(hoặc `Qwen3.5-35B-A3B`)* | ~30–35B Total (**~3.3B active**) | Đối chứng trực tiếp với Dense 32B: cùng dung lượng tổng ~30B nhưng chỉ kích hoạt 3B/token — liệu MoE siêu thưa có bị "gãy" khi theo dõi trạng thái Agent dài hơi không? |
| **3. Dense Large Cổ Điển** | `meta-llama/Llama-3.3-70B-Instruct` | 70B Dense (70B active) | Mốc chuẩn kinh điển của hệ sinh thái Âu-Mỹ để đo sự tiến bộ giữa các thế hệ. |
| **4. Multimodal MoE Thế Hệ Mới (Meta)** | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | 109B Total (**17B active**) | Đại diện Llama 4 với cửa sổ ngữ cảnh siêu dài, rất đáng test xem long-context có cứu được lỗi tràn lịch sử Agent không. |
| **5. Heavy Open-Weight MoE (OpenAI)** | `openai/gpt-oss-120b` | 117B Total (**5.1B active**, MXFP4) | Chạy vừa khít trên **1 GPU 80GB duy nhất** nhờ MXFP4, bản quyền Apache 2.0, đại diện hướng huấn luyện tool-use của OpenAI trong thế giới open-weight. |
| **6. Hybrid Reasoning MoE (Zhipu / Qwen-Next)** | `zai-org/GLM-4.5-Air` *(hoặc `Qwen/Qwen3-Next-80B-A3B`)* | 106B Total (12B active) / 80B (3B active) | Rất mạnh về coding/agentic reasoning ở tầm ~100B, giúp kiểm tra trần trên của phân khúc "lớn vừa phải". |

---

## 5. Cách Chạy & Thu Thập Dữ Liệu Để "Đào Ra Novelty" (Không Cần Distillation)

Mentor nhận xét rất sắc: *"Distillation là cách dễ nhất, và sẽ không có gì để mình distillation đâu -> phải nghĩ cách khác"*. Với model tầm 30B–120B, distill từ model to hơn vừa quá đắt, vừa thiếu tính mới.

Muốn tìm ra **"cách khác"** (nhẹ, không cần train lại toàn bộ 70B–120B, nhưng tăng điểm mạnh và viết thành paper hay), quá trình chạy Empirical Study phải ghi log toàn bộ **Trajectory (chuỗi Thought $\to$ Action $\to$ Observation)** và bóc tách **6 chỉ số chẩn đoán (Diagnostic Metrics)** sau:

1. **Task Resolution & Stability ($Pass@1$ vs. $Pass^3$ / Variance):**
   * Theo cảnh báo từ `arXiv:2609.33812` (*Identical Runs, Different Results*), chạy ít nhất **3 seeds** trên tập chẩn đoán để đo độ bất ổn định. Nếu `Pass@3` (ít nhất 1 trong 3 lần giải đúng) của OS LLM cao gần bằng Closed LLM nhưng `Pass@1` và `Pass^3` (cả 3 lần cùng đúng) lại thấp $\to$ **Tri thức model đã đủ, lỗi nằm ở Action Selection / Verification!** (Đây là mỏ vàng cho hướng Test-time Self-Verification / State Pruning mà không cần Distillation!).
2. **Horizon Decay Curve (Độ sụt giảm hiệu năng theo số bước $t$):**
   * Vẽ biểu đồ tỷ lệ thành công theo độ dài trajectory (5 bước, 15 bước, 30+ bước). OS LLM thường sụp đổ ở bước thứ $t > 15$ do **Context Pollution** (lịch sử bash/tool output cũ làm nhiễu sự chú ý).
3. **Thinking-Token Paradox (Bật vs. Tắt `Thinking Mode` trên `Qwen3-32B` / `GLM-4.5-Air`):**
   * So sánh cùng 1 model khi bật/tắt suy luận chuỗi dài: suy luận dài ở mỗi bước có giúp giải được nhiều task hơn không, hay làm **tràn context sớm hơn và lặp suy nghĩ (over-thinking / looping)**?
4. **Dense vs. Ultra-Sparse MoE Breakdown (`Qwen3-32B` vs. `Qwen3-30B-A3B` / `Qwen3-Next-80B-A3B`):**
   * Kiểm tra xem kiến trúc kích hoạt ít tham số (3B–5B active) bị yếu cụ thể ở khâu nào: *Lập kế hoạch ban đầu*, *Sinh đúng cú pháp tool/patch*, hay *Phục hồi sau khi nhận thông báo lỗi (Error Recovery)*?
5. **Failure Mode Taxonomy (Phân loại tự động các ca thất bại thành 5 nhóm):**
   * *(F1) Tool/Syntax Malformation:* Gọi sai định dạng JSON/bash command.
   * *(F2) Stagnation / Action Looping:* Lặp đi lặp lại lệnh cũ dù đã báo lỗi.
   * *(F3) Premature Termination / Hallucinated Success:* Chưa sửa xong hoặc chưa chạy test kiểm tra đã vội kết luận hoàn thành.
   * *(F4) Context Overflow / Lost-in-the-Middle:* Quên yêu cầu/ràng buộc ban đầu khi output của terminal quá dài.
   * *(F5) Destructive / Boundary Overstep:* Sửa nhầm file test, phá hỏng môi trường sandbox.
6. **Cost & Efficiency Telemetry:** Tổng Input/Output/Thinking Tokens, số lượt tương tác trung bình, thời gian hoàn thành 1 task.

---

## 6. Dự Phóng Các Hướng Novelty "Không Cần Distillation" Sẽ Lộ Ra Sau Empirical Study

Khi có bảng số liệu từ Mục 5, các hướng cải tiến không cần Distillation truyền thống rất sáng giá cho model 30B–120B gồm:

* **Nếu thấy `Pass@3` cao nhưng `Pass@1` thấp + hay dừng sớm (F3):** Làm cơ chế **Execution-Grounded Critic / Lightweight Step Verifier** hoặc **Tree/Branch Rollout tại các nút rẽ quan trọng** (chỉ phân nhánh khi lệnh bash/tool trả về lỗi).
* **Nếu thấy gãy mạnh ở $t > 15$ bước do rác terminal/tool output (F4):** Làm cơ chế **Agentic Context Compaction / Structured State Memory** (tự động nén raw terminal logs thành tóm tắt trạng thái có cấu trúc sau mỗi pha con, giữ context luôn gọn và sắc).
* **Nếu thấy bật `Thinking` suốt cả quá trình gây tốn token và lặp (F2):** Làm cơ chế **Adaptive Reasoning Effort / Switchable Thinking** (chỉ bật chế độ Deep Thinking ở bước lập kế hoạch đầu và khi gặp lỗi bất ngờ; tắt Thinking ở các bước đọc file/chạy lệnh thông thường).
* **Nếu muốn có huấn luyện nhẹ (Training-based nhưng KHÔNG cần Teacher ngoài):** Làm **Self-Play / On-Policy Self-Improvement hoặc Step-level Preference Tuning (LoRA)** từ chính các nhánh thành công vs. thất bại của bản thân con OS LLM đó trên sandbox (không cần mua dữ liệu từ GPT/Claude).

---

## 7. Lộ Trình Bắt Đầu Ngay Trong 3 Tuần Tới

* **Tuần 1 — Dựng Hạ Tầng Chuẩn Hóa (Zero-Bug Pipeline):**
  1. Cài đặt engine phục vụ model thống nhất (`vLLM` hoặc `SGLang` xuất chuẩn OpenAI-compatible API local) để mọi agent harness gọi vào cùng một giao diện.
  2. Dựng 3 Docker/Eval Harnesses: **`Harbor` (`Terminal-Bench 2.0`)**, **`mini-SWE-agent` (`SWE-bench Verified`)**, và **`BFCL V4`**.
  3. Chạy smoke-test 10 tasks mỗi bộ trên 1 model đầu tiên (`Qwen3-32B` hoặc `Qwen3-30B-A3B`) để đảm bảo pipeline log đầy đủ full JSON trajectories.
* **Tuần 2 — Chạy Thực Nghiệm Chính (Main Empirical Grid):**
  1. Chạy full **Terminal-Bench 2.0 (89 tasks)** và **BFCL V4 Multi-turn** cho cả 5–6 OS models (bao gồm cặp bật/tắt Thinking trên `Qwen3-32B`).
  2. Chạy **SWE-bench Verified** (bắt đầu với 100-task stratified subset cho cả 6 models $\to$ chạy full 500 tasks cho 3–4 đại diện tiêu biểu nhất tùy quỹ GPU).
* **Tuần 3 — Phân Tích Chẩn Đoán & Họp Chốt Novelty Với Mentor:**
  1. Đối chiếu trực tiếp với bảng điểm official của `Claude Opus 4.5/4.6`, `GPT-5.2`, `Gemini 3 Pro/Flash`.
  2. Chạy script bóc tách 5 nhóm lỗi (F1–F5), đường cong suy giảm theo độ dài bước và chênh lệch `Pass@1` vs `Pass@3`.
  3. Từ điểm nghẽn chiếm tỷ trọng lỗi lớn nhất (ví dụ >40% ca hỏng đến từ Context Pollution hoặc Error Recovery Loop), khóa cứng thuật toán cải tiến cho bài báo chính.
