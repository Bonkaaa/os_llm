# Báo Cáo Tổng Quan Nghiên Cứu: Năng Lực Của Open-Source LLM Trong Agentic Systems & Đề Xuất Baseline

**Ngày tổng hợp:** 03/12/2026  
**Phạm vi trọng tâm:** Các công bố trong khoảng 6 tháng gần đây (06/2026 – 11/2026, kèm một số neo nền tảng đầu 2026 có mã nguồn/benchmark chuẩn) về **Open-Source / Small Language Model (SLM) + Agent**, **Distillation**, **Agentic Reinforcement Learning (RL)** và **bài toán doanh nghiệp / dữ liệu nhạy cảm**.

---

## 1. Bức Tranh Toàn Cảnh: Open-Source LLM Đang Đứng Ở Đâu Khi Làm Agent?

Trong năm 2026, đánh giá năng lực agent của các mô hình mã nguồn mở (open-weight/open-source) đã dịch chuyển mạnh từ các bài test hỏi-đáp tĩnh sang **môi trường tương tác đa lượt (multi-turn)**, **gọi công cụ/API phức tạp**, **xử lý sự cố biên dịch/terminal**, và **tuân thủ ràng buộc an toàn – bảo mật**.

### 1.1. Khoảng cách giữa Open-Weight lớn và Small Open-Source (0.6B–8B)
* **Ở phân khúc model mở cỡ lớn:** Theo theo dõi thực nghiệm (Epoch AI và các bảng xếp hạng mở), nhóm open-weight đầu bảng (như DeepSeek, Qwen, GLM) chỉ còn trễ sau các frontier closed model khoảng **2–4 tháng** và chênh lệch khoảng **6–10 điểm** trên thang chuẩn hóa 100 điểm. Tuy nhiên, chi phí tự host các mô hình khổng lồ này vẫn quá cao đối với đa số doanh nghiệp vừa và nhỏ.
* **Ở phân khúc Small Language Models (SLM, $\le$ 8B tham số — phù hợp on-premise ít GPU):** Nếu dùng **zero-shot thuần**, các SLM mã nguồn mở vẫn **yếu đáng kể** ở các tác vụ agent dài hơi. Ví dụ, trên benchmark **AppWorld**, mô hình `Qwen3-4B` ở chế độ zero-shot chỉ đạt **14.88%** độ chính xác (`arXiv:2608.07169`).
* **Các điểm nghẽn cố hữu của SLM Agent được chỉ ra trong y văn 2026:**
  1. **Sụp đổ do tính tổng quát kém ("Generality Sinks"):** Nghiên cứu *General Agent Evaluation* (`arXiv:2602.22953`, 02/2026) chỉ ra rằng các model open-weight thường sụp đổ hiệu năng có hệ thống khi chuyển sang một số kiến trúc agent hoặc giao thức khác nhau (ví dụ tool-calling vs. MCP vs. CLI vs. code-gen), trong khi thay đổi kiến trúc scaffold có thể làm hiệu năng dao động tới **12 điểm %**.
  2. **Kẹt vòng lặp ("Progress Stagnation"):** Khi chuỗi Reason–Act–Observe kéo dài, SLM chưng cất bằng SFT truyền thống dễ lặp đi lặp lại một chiến lược sai mà không tiến triển (`arXiv:2610.19439`, 10/2026).
  3. **Thiếu nhận thức về tác dụng phụ của Tool ("Effect Blindness"):** SLM thường tự ý gọi các thao tác có tính phá hủy (xóa dữ liệu, ghi đè, thanh toán) mà không hỏi xác nhận, gọi lặp thao tác ghi, hoặc thực hiện tuần tự từng bước gây lãng phí token (`arXiv:2610.35981`, 10/2026; `arXiv:2611.02978`, 11/2026).
  4. **Độ dao động giữa các lần chạy (Run-to-Run Variance):** Nghiên cứu *Identical Runs, Different Results* (`arXiv:2609.33812`, 09/2026) chứng minh coding agent chạy trên open-weight endpoint có biến thiên đáng kể qua hàng trăm lần lặp giống hệt nhau; do đó benchmark nghiêm túc cần đo tính ổn định (như $Pass^k$ hoặc lặp nhiều lần) thay vì một lần chạy đơn lẻ.

### 1.2. Tin vui cho hướng Enterprise & On-Premise
* **Không nhất thiết phải chạy đua kích thước:** Nhiều paper cuối 2026 chứng minh rằng khi kết hợp **Distillation thông minh**, **Agentic RL (GRPO-style)** hoặc **Hierarchical Memory**, các SLM open-source kích thước **4B–8B** (tiêu biểu là dòng `Qwen3-4B`, `Qwen3-8B`, `Phi-4-mini`, `Falcon3-3B`) có thể đạt hoặc tiệm cận mô hình teacher lớn gấp hàng chục lần trên các tác vụ chuyên biệt.
* **Lợi thế tuyệt đối ở tác vụ nhạy cảm & quản trị dữ liệu:** Dữ liệu thực tế từ `AgentLeak` (`arXiv:2602.11510`) và các benchmark chạy local (`arXiv:2607.21482`, `arXiv:2607.20216`) củng cố trực tiếp luận điểm của mentor: *doanh nghiệp cần mô hình chạy nội bộ (cloud-free / on-premise) không chỉ vì chi phí mà vì rủi ro rò rỉ dữ liệu qua các kênh trung gian khi agent tương tác tool và bộ nhớ.*

---

## 2. Tổng Hợp Các Paper Tiêu Biểu (06/2026 – 11/2026 & Neo Tham Chiếu Đầu 2026)

### Nhóm A: Đánh Giá Năng Lực, An Toàn & Bảo Mật Của Open-Source / SLM Agent

| Tên Paper | Thời gian & arXiv | Mô hình / Môi trường đánh giá | Phát hiện & Kết quả nổi bật | Tài nguyên / Code |
| :--- | :--- | :--- | :--- | :--- |
| **CAREFUL-Bench: Effect-Aware, Judge-Free Evaluation of Multi-Turn LLM Function Calling** (Kovalenko & Redchych) | **11/2026** [`arXiv:2611.02978`](https://arxiv.org/abs/2611.02978) | Mở rộng BFCL Multi-turn (128 functions), gắn nhãn destructive writes ($\kappa = 0.87$) | Thứ hạng vĩ mô open-source giữ ổn định ($\rho \approx 0.98\text{–}0.99$), nhưng metric cũ giấu nhiều lỗi: gọi nhầm thao tác phá hủy không xin phép, ghi lặp, bước thừa tốn tới **28% input tokens**; hint tĩnh trong tài liệu API hầu như vô tác dụng. | Replay scorer không cần LLM-judge |
| **Small Agents Should Know What Their Tools Do** (*EffectWorld* — Kovalenko & Redchych) | **10/2026** [`arXiv:2610.35981`](https://arxiv.org/abs/2610.35981) | `Qwen3-4B`, `Qwen3-1.7B`, `Phi-4-mini`, `Falcon3-3B` + BFCL | Định nghĩa tool kèm effect type (`pure`, `read`, `write`, `destructive`), idempotence & resource footprint. Train LoRA trên trajectory tối ưu giúp tăng mạnh độ chính xác BFCL multi-turn và giảm output token. | EffectWorld + Replay Verifier |
| **Identical Runs, Different Results: Benchmarking AI Coding Agents on Open-Weight Models** | **09/2026** [`arXiv:2609.33812`](https://arxiv.org/abs/2609.33812) | Coding agents trên các open-weight endpoints | Phân tích hàng trăm lần chạy lặp lại; chỉ ra phương sai lớn giữa các run, sai khác tuân thủ (compliance) và chi phí thực tế khi benchmark open-weight agent. | Dữ liệu & code tái lập (link trong paper) |
| **AppWorld-UL: Benchmarking Diverse Agent-User Interactions for Tool-Use** | **07/2026** [`arXiv:2607.20536`](https://arxiv.org/abs/2607.20536) | 516 task trên 9 app / 457+ APIs (user-in-the-loop) | Ép agent xử lý mục tiêu mơ hồ (clarification), nhiệm vụ bất khả thi, và xin xác nhận (confirmation). Ngay cả frontier closed model như Claude Opus 4.7 cũng chỉ đạt **48.6%** overall (**35.7%** compositional). | Mở rộng chính thức của AppWorld |
| **Small, Free, and Effective: Orchestrating Open-Weight Small Language Models to Outperform Single LLM for Malware Analysis** | **07/2026** [`arXiv:2607.20216`](https://arxiv.org/abs/2607.20216) | 11 open-weight SLMs trên Meta **CyberSecEval** | Hệ thống multi-agent phối hợp `Qwen3-4B` + `Foundation-Sec-8B` đạt **35.30%** accuracy, vượt các baseline chuyên an ninh mạng đơn lẻ và frontier ungrounded LLMs. | Multi-agent & debate pipelines |
| **Agentic coding without the cloud: evaluating open-weight large language models on longitudinal data preparation tasks** | **07/2026** [`arXiv:2607.21482`](https://arxiv.org/abs/2607.21482) | Open-weight LLMs chạy local (31–35B trên phần cứng phổ thông) | Đánh giá agent dọn dẹp/hòa hợp dữ liệu y tế – dân số bị hạn chế quản trị (cloud-free). Model 31–35B đạt tới **87.9%** task completion. | Framework đánh giá mã nguồn mở |
| *(Tham chiếu đầu 2026)* **AgentLeak: A Benchmark for Internal-Channel Privacy Leakage in Multi-Agent LLM Systems** | **02/2026** (IEEE Access) [`arXiv:2602.11510`](https://arxiv.org/abs/2602.11510) | 1.000 kịch bản (Healthcare, Finance, Legal, Corporate) trên 7 kênh | Chứng minh chỉ kiểm tra output cuối cùng bỏ sót **41.7%** vi phạm bảo mật; kênh giao tiếp nội bộ giữa các agent rò rỉ tới **68.8%**. | [`Privatris/AgentLeak`](https://github.com/Privatris/AgentLeak) |
| *(Tham chiếu đầu 2026)* **General Agent Evaluation** (*Exgentic* — IBM Research) | **02/2026** [`arXiv:2602.22953`](https://arxiv.org/abs/2602.22953) | 5 architectures $\times$ 5 backbones (3 closed, 2 open) $\times$ 6 benchmarks | Đưa ra khái niệm "generality sinks" của open-weight model across protocols (MCP, CLI, code-gen, tool-calling). | [`Exgentic/exgentic`](https://github.com/Exgentic/exgentic) |

---

### Nhóm B: Các Phương Pháp Cải Thiện (Distillation & Agentic RL Cho SLM)

| Phương pháp / Paper | Thời gian & arXiv | Cơ chế cốt lõi | Kết quả định lượng chính | Code / Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **ProD: Progress-Aware Distillation for Mitigating Stagnation in Small Language Model Agents** (NeurIPS 2026) | **10/2026** [`arXiv:2610.19439`](https://arxiv.org/abs/2610.19439) | Đo khoảng cách tiến triển (stagnation gap) theo từng lượt giữa student và teacher; thêm penalty dạng SimPO margin để phạt hành vi lặp vô ích. | Đánh giá trên 8 SLM (Qwen, Llama, Gemma). Trên HotpotQA, `Qwen3-4B` đạt **70.8%** (gần sát teacher GPT-4.1 **71.0%**); tăng trung bình **+29.2%** vs base, **+4.7%** vs SFT; giảm **-11.6%** số lượt & **-20.7%** tokens. | [`CaoYuanpu/ProD`](https://github.com/CaoYuanpu/ProD) |
| **AMD: Agent Memory Distillation: Empowering Small LLM Agents with Hierarchical Teacher Memory** (KAIST) | **08/2026** [`arXiv:2608.07169`](https://arxiv.org/abs/2608.07169) | **Training-free**: chưng cất trajectory thành công của teacher thành 3 tầng memory (*Workflow*, *Subtask* chủ động + *Function* phản ứng khi lỗi tool) cho SLM 4B–8B. | `Qwen3-4B` trên **AppWorld** tăng từ **14.88%** $\to$ **49.40%** (**+34.52%p**). Trung bình tăng **+27.2%p** (AppWorld), **+11.2%p** (BFCL V3), **+3.4%p** (ToolSandbox). | [`taeilkim2465/agentic_memory_distillation`](https://github.com/taeilkim2465/agentic_memory_distillation) |
| **Distilled Reinforcement Learning for LLM Post-training** | **07/2026** [`arXiv:2607.17247`](https://arxiv.org/abs/2607.17247) | Tích hợp tín hiệu teacher trực tiếp vào policy gradient (Reverse Importance Sampling + Clipping, Negative Sample Reset, Sequence Geometric Norm). | Vượt RL chuẩn và On-Policy Distillation thuần ở cả `Pass@1` và `Pass@k`; hỗ trợ **distill khác họ model (cross-family)** không bị sụp đổ. | [`597358816/Distilled-RL`](https://github.com/597358816/Distilled-RL) |
| **Building Multi-Task Agentic LLMs via Two-Phase Distillation** (Tsinghua & Ant Group) | **06/2026** [`arXiv:2606.30044`](https://arxiv.org/abs/2606.30044) | Pha 1: Off-policy SFT gom nhiều RL experts đơn tác vụ. Pha 2: On-policy refinement (reverse KL) để khắc phục mode-covering collapse ở student nhỏ. | Hợp nhất thành công nhiều chuyên gia RL thành một agent SLM đa nhiệm tiệm cận hiệu năng từng expert đơn lẻ. | Theo dõi tại `chrisliu298/awesome-on-policy-distillation` |
| **SDAR: Self-Distilled Agentic Reinforcement Learning** (ZJU, Meituan, Tsinghua) | **05/2026** [`arXiv:2605.15155`](https://arxiv.org/abs/2605.15155) | Kết hợp GRPO với On-Policy Self-Distillation (OPSD) qua **token-level sigmoid gate** (tăng trọng số token tích cực, làm dịu phạt sai lệch do môi trường tool nhiễu). | Trên Qwen2.5/Qwen3, vượt GRPO chuẩn **+9.4%** (ALFWorld), **+10.2%** (WebShop-Acc), **+7.0%** (Search-QA). | [`ZJU-REAL/SDAR`](https://github.com/ZJU-REAL/SDAR) |
| **SOD: Step-wise On-policy Distillation for Small Language Model Agents** | **05/2026** [`arXiv:2605.07725`](https://arxiv.org/abs/2605.07725) | Theo dõi phân kỳ từng bước (step-level divergence) khi suy luận kèm tool; tự động giảm trọng số teacher tại vùng student đã đi chệch để tránh nhiễu. | Tăng tới **20.86%** so với baseline mạnh thứ nhì; student `0.6B` đạt **26.13%** (avg@32) trên AIME 2025. | [`YoungZ365/SOD`](https://github.com/YoungZ365/SOD) |
| **BunshinRL: Splitting Live Agent Workspaces for Memory-Efficient Agentic RL** | **11/2026** [`arXiv:2611.10453`](https://arxiv.org/abs/2611.10453) | Hạ tầng rollout RL cho agent (container copy-on-write forking + tool-prefix caching). | Giảm tới **43%** peak memory và **23%** rollout latency khi train Agentic RL. | Hạ tầng tham khảo cho nhóm ít VRAM |

---

## 3. Lựa Chọn Baseline Phù Hợp Nhất Cho Hướng Nghiên Cứu Của Bạn

Dựa trên thực tế **nguồn lực tính toán hạn chế**, **không chạy đua pre-train**, và **mục tiêu bài toán doanh nghiệp / dữ liệu nhạy cảm**, `Qwen3-4B` và `Qwen3-8B` hiện là hai backbone open-source chuẩn mực nhất (được dùng lặp lại trong hầu hết các paper NeurIPS/arXiv 2026 ở trên).

Dưới đây là **3 ứng viên Baseline** tùy theo tài nguyên GPU và hướng cải tiến bạn chọn:

### Lựa chọn 1 (Khuyên dùng nhất nếu có 1–2 GPU để fine-tune / RL): **ProD** hoặc **SDAR**
* **Baseline A — `ProD` (`arXiv:2610.19439` | GitHub: `CaoYuanpu/ProD`):**
  * *Điểm mạnh:* Paper vừa được nhận tại **NeurIPS 2026**, code sạch, nhắm thẳng vào bài toán thực tế của SLM agent (0.6B–8B) là **kẹt vòng lặp và tốn token**.
  * *Cách tận dụng:* Dùng `ProD` làm baseline trên `Qwen3-4B` để đo độ chính xác + số lượt + token trên các benchmark tool-use nhạy cảm (như BFCL / CAREFUL-Bench hoặc kịch bản doanh nghiệp).
* **Baseline B — `SDAR` (`arXiv:2605.15155` | GitHub: `ZJU-REAL/SDAR`):**
  * *Điểm mạnh:* Là đại diện tiêu biểu cho **Agentic RL + On-Policy Self-Distillation** trên nền GRPO. Rất phù hợp nếu mentor muốn bạn đi sâu vào hướng RL post-training.

### Lựa chọn 2 (Khuyên dùng nhất nếu GPU cực kỳ eo hẹp hoặc cần kết quả benchmark nhanh): **AMD (Agent Memory Distillation)**
* **Paper:** `arXiv:2608.07169` | **GitHub:** [`taeilkim2465/agentic_memory_distillation`](https://github.com/taeilkim2465/agentic_memory_distillation)
* *Điểm mạnh:* **Không cần train weights (training-free)**, tích hợp sẵn 3 benchmark tool-use chuẩn công nghiệp (`AppWorld`, `BFCL V3`, `ToolSandbox`), có sẵn số liệu baseline cho `Qwen3-4B` (zero-shot 14.88% $\to$ AMD 49.40% trên AppWorld).
* *Cách tận dụng:* Bạn có thể tái lập cực nhanh trên 1 GPU tầm trung để có bảng so sánh "OS LLM agent hiện tại ở đâu", sau đó cải tiến bằng cách **kết hợp Memory Distillation với LoRA / On-Policy RL nhẹ** hoặc bổ sung lớp kiểm soát bảo mật/effect safety.

### Lựa chọn 3 (Khuyên dùng nhất nếu bám sát claim "Task nhạy cảm của doanh nghiệp"): **CAREFUL-Bench / EffectWorld + AgentLeak**
* **Benchmarks:** [`arXiv:2611.02978`](https://arxiv.org/abs/2611.02978) (CAREFUL-Bench) + [`arXiv:2610.35981`](https://arxiv.org/abs/2610.35981) (EffectWorld) + [`Privatris/AgentLeak`](https://github.com/Privatris/AgentLeak) (`arXiv:2602.11510`).
* *Điểm mạnh:* Nếu paper của bạn nhấn mạnh *"doanh nghiệp cần OS model vì task nhạy cảm"*, thì chỉ đo Accuracy/Success Rate (như HotpotQA hay WebShop) sẽ **chưa đủ sức thuyết phục** reviewer. Bộ benchmark này cho phép đo trực tiếp:
  * Tỷ lệ gọi nhầm hàm phá hủy dữ liệu khi chưa xin phép (*Unrequested Destructive Calls*).
  * Tỷ lệ xin xác nhận thành công (*Confirmation Compliance*).
  * Tỷ lệ rò rỉ dữ liệu nhạy cảm qua tool arguments, logs và bộ nhớ nội bộ (*Internal-Channel Privacy Leakage*).

---

## 4. Gợi Ý 3 Hướng Novelty Khả Thi Cho Paper

Từ khoảng trống giữa **Nhóm A (Đánh giá an toàn/nhạy cảm)** và **Nhóm B (Distillation/RL cho SLM)**, bạn có thể chọn 1 trong 3 hướng novelty rõ ràng sau:

1. **Hướng 1 — Effect- & Confirmation-Aware Agentic RL / Distillation (Mới & thực dụng cao):**
   * *Khoảng trống:* Các phương pháp SOTA như `ProD`, `SDAR`, `SOD` mới chỉ tối ưu *task success* và *token efficiency*, hoàn toàn bỏ qua *destructive side-effects* và *khả năng hỏi lại user khi tác vụ nhạy cảm* (vấn đề được `CAREFUL-Bench` và `AppWorld-UL` chỉ ra là điểm yếu chí tử hiện nay).
   * *Đề xuất:* Đưa **Effect-aware / Confirmation-aware Reward** (không cần LLM-judge, dùng replay verifier kiểu EffectWorld/CAREFUL-Bench) vào vòng lặp RL (`SDAR`/`GRPO`) hoặc margin distillation (`ProD`) trên `Qwen3-4B/8B`.
2. **Hướng 2 — Privacy-Preserving Agentic Distillation cho SLM On-Premise:**
   * *Khoảng trống:* Doanh nghiệp sợ rò rỉ dữ liệu nhạy cảm (PII, tài chính, y tế) qua tool inputs ($C_3$), logs ($C_6$), và inter-agent messages ($C_5$) như `AgentLeak` chứng minh (miss 41.7% nếu chỉ kiểm tra output).
   * *Đề xuất:* Thiết kế pipeline chưng cất dữ liệu tổng hợp nội bộ + **Privacy-constrained Policy Optimization** (phạt rò rỉ theo từng kênh nội bộ trong lúc RL/distill) để `Qwen3-4B/8B` vừa làm được việc, vừa đạt tỷ lệ rò rỉ thấp hơn cả frontier model không được tinh chỉnh cho chính sách nội bộ.
3. **Hướng 3 — Hybrid Memory-Guided On-Policy Distillation (Tối ưu cho lab ít GPU):**
   * *Khoảng trống:* `AMD` (memory, training-free) tăng rất mạnh từ 14.88% lên 49.40% trên AppWorld nhưng vẫn còn trần hiệu năng; ngược lại, RL từ đầu (`GRPO`/`SDAR`) tốn rất nhiều rollout thất bại ở giai đoạn đầu trên model nhỏ.
   * *Đề xuất:* Dùng Hierarchical Teacher Memory (`AMD`) làm bộ khởi tạo/dẫn hướng rollout (warm-start exploration) trong quá trình On-Policy RL/Distillation (`ProD` hoặc `SDAR`), giúp SLM hội tụ nhanh với ít GPU hơn và vượt trần của phương pháp chỉ dùng memory.

---

## 5. Lộ Trình Thực Nghiệm Gợi Ý (4 Bước Tinh Gọn)

1. **Bước 1 — Dựng Sandbox & Reproduce Baseline (1–2 tuần):** Chạy `Qwen3-4B` và `Qwen3-8B` (hoặc `Qwen3-1.7B` nếu VRAM < 16GB) trên 1 bộ benchmark tool-use có sẵn như **BFCL v3 / CAREFUL-Bench** hoặc **AppWorld** thông qua repo `AMD` (`taeilkim2465/agentic_memory_distillation`) hoặc `ProD` (`CaoYuanpu/ProD`).
2. **Bước 2 — Chẩn đoán lỗi (Error Analysis):** Thống kê 4 loại lỗi của OS model trước và sau baseline: *(a) sai format/tham số tool*, *(b) kẹt vòng lặp (stagnation)*, *(c) tự ý gọi hàm destructive không hỏi*, *(d) rò rỉ thông tin nhạy cảm vào tool args/logs*.
3. **Bước 3 — Thử nghiệm Cải tiến (Novelty):** Áp dụng đề xuất (ví dụ: thêm Effect/Privacy penalty vào `ProD`/`SDAR` hoặc kết hợp Memory + LoRA/GRPO) trên cùng backbone `Qwen3-4B/8B` và so sánh **cả độ chính xác, chi phí token, lẫn độ an toàn/riêng tư**.
4. **Bước 4 — Đánh giá độ ổn định & Chi phí phần cứng:** Chạy lặp nhiều seed (theo khuyến nghị của `arXiv:2609.33812`) và báo cáo rõ VRAM peak, latency, thông lượng khi host local — đây là bằng chứng thực nghiệm thuyết phục nhất cho lập luận *"doanh nghiệp ít tiền vẫn tự host an toàn được"*.
