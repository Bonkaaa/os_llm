# Định Hướng Novelty & Lộ Trình Nghiên Cứu: Self-Hosted Open-Source LLM Agent Cho Doanh Nghiệp

**Ngày lập:** 05/12/2026  
**Bài toán xuất phát:** Doanh nghiệp e ngại gửi dữ liệu/quy trình nhạy cảm lên các cloud provider (OpenAI, Gemini, Anthropic), nên xu hướng thực tế là **tự host Open-Source LLM (thường ở quy mô 4B–14B hoặc MoE ~30B-A3B để vừa túi tiền server)** nhằm chạy cả các tác vụ vận hành thường ngày lẫn tác vụ nhạy cảm.

---

## 1. Phân Tích Nút Thắt Thực Tế: Vì Sao Doanh Nghiệp Tự Host OS LLM Chạy Agent Hay Thất Bại?

Nếu bạn viết paper chỉ nói *"chúng tôi fine-tune/distill để tăng 5% điểm benchmark chung chung"*, reviewer sẽ thấy thiếu điểm nhấn. Nhưng nếu đặt đúng vào bối cảnh **Self-Hosted Enterprise Agent**, có **3 mâu thuẫn (paradoxes/bottlenecks) rất đắt giá** mà các paper 2026 mới chỉ chạm tới một nửa:

1. **Mâu thuẫn giữa "Làm được việc" và "Tuân thủ quy trình / An toàn thao tác" (Capability vs. Policy & Effect Safety):**
   * Tác vụ thường ngày trong doanh nghiệp (CRM, ERP, duyệt đơn, sửa DB, CSKH nội bộ) luôn đi kèm **SOP (quy trình chuẩn)** và các hàm có tác động thật (`write`, `delete`, chuyển tiền, gửi mail).
   * Các phương pháp train OS Agent hiện tại (`ProD`, `SDAR`, `SOD`) chỉ tối ưu *hoàn thành task nhanh* $\to$ làm model hành động hấp tấp, tự ý gọi hàm phá hủy không xin xác nhận (`CAREFUL-Bench`, `arXiv:2611.02978`), đoán mò khi thiếu thông tin thay vì hỏi lại (`AppWorld-UL`, `arXiv:2607.20536`), hoặc tạo lỗi sai logic ngầm (`arXiv:2607.21482`).
   * Ngược lại, các giải pháp chặn bằng luật cứng bên ngoài (`SOCpilot`, `AC4A`, `ActPlane`) chỉ *chặn lệnh sai*, khiến OS LLM nhỏ bị bối rối và lặp lỗi liên tục vì bản thân model không hiểu cách điều chỉnh kế hoạch.
2. **Nghịch lý Chưng cất Không Lộ Dữ Liệu ("The Enterprise Distillation Paradox"):**
   * Muốn con OS LLM tự host giỏi nghiệp vụ công ty thì cần fine-tune/distill. Nhưng nếu không dám gửi dữ liệu thật lên Gemini/OpenAI lúc chạy thật, thì **lúc train càng không được phép gửi log/DB thật của công ty lên Gemini/OpenAI để nhờ sinh dữ liệu Teacher!**
   * Hơn nữa, ngay cả khi chạy 100% nội bộ, dữ liệu nhạy cảm của phòng ban này vẫn rò rỉ sang logs, tool arguments hoặc agent của phòng ban khác (`AgentLeak`, `arXiv:2602.11510` chỉ ra 41.7% vi phạm nằm ở kênh nội bộ).
3. **Bức tường VRAM & Phình Context trên Server Tự Host (Local Hardware Wall):**
   * Server doanh nghiệp tự host có KV-cache hạn chế. Nhưng gắn Agent vào hệ thống tool nội bộ (đặc biệt qua MCP) làm phình context gấp **10x–32x** (`mcp-vs-cli-bench`), cộng với tật lặp bước thừa của OS LLM (tốn thêm tới 28% input tokens trên BFCL) làm nghẽn server rất nhanh.

---

## 2. Đề Xuất 3 Hướng Phát Triển Novelty Hợp Lý Nhất (Xếp Theo Độ Khả Thi & Dễ Đăng Bài)

### Hướng 1 (Khuyên dùng số 1): Policy- & Effect-Aware Post-Training cho Self-Hosted OS Agent
* **Ý tưởng cốt lõi:** Dạy các mô hình Open-Source vừa/nhỏ (`Qwen3-4B`, `Qwen3-8B`, `Qwen3-14B`) **nội tâm hóa (internalize) nhận thức về tác động công cụ (tool effects) và quy trình doanh nghiệp (SOPs)** ngay trong trọng số, thay vì chỉ tối ưu điểm hoàn thành task mù quáng hoặc phụ thuộc hoàn toàn vào bộ chặn bên ngoài.
* **Điểm mới kỹ thuật (Novelty):**
  * Xây dựng cơ chế **Gated Multi-Objective Agentic RL / Margin Distillation** (kế thừa nền code nhẹ của `ProD` [`arXiv:2610.19439`] hoặc `SDAR` [`arXiv:2605.15155`]).
  * Thay vì dùng LLM-as-a-judge đắt đỏ, dùng **Deterministic Replay & Policy Verifier** (kiểu `CAREFUL-Bench` / `EffectWorld`) để chấm thưởng theo từng bước (step-level reward):
    1. Thưởng hoàn thành đúng trạng thái đích;
    2. Phạt nặng các lệnh `destructive/non-idempotent write` khi chưa có bước xác nhận (`Confirm`);
    3. Thưởng chủ động dừng lại hỏi (`Clarify/Ask`) khi tham số mơ hồ hoặc chạm ngưỡng chính sách;
    4. Phạt đọc lặp / ghi lặp gây tốn context.
* **Vì sao hợp lý cho bạn?**
  * **Story cực khớp lời mentor:** Doanh nghiệp tự host OS LLM cho tác vụ nhạy cảm & thường ngày không chỉ cần "chạy offline", mà cần **"đáng tin cậy, không phá hoại DB, biết hỏi khi gặp ca nhạy cảm"**.
  * **Chi phí GPU thấp:** Train LoRA + GRPO / SimPO-margin cho model 4B–8B chạy vừa trên 1–2 GPU 24GB–48GB.
  * **Benchmark chuẩn, mới tinh:** `CAREFUL-Bench` (`arXiv:2611.02978`), `TAU-bench / tau2-bench` (Retail, Airline, Telecom SOPs), `AppWorld-UL` (`arXiv:2607.20536`).

---

### Hướng 2 (Khuyên dùng số 2): Privacy-Safe On-Premise Adaptation & Least-Privilege Agent (Không Lộ Dữ Liệu Thật, Không Rò Rỉ Nội Bộ)
* **Ý tưởng cốt lõi:** Giải bài toán *"Làm sao doanh nghiệp huấn luyện và vận hành một OS Agent chuyên biệt cho tác vụ nhạy cảm mà: (1) lúc train không cần gửi dữ liệu thật ra cloud teacher, và (2) lúc chạy không làm rò rỉ dữ liệu nhạy cảm qua các kênh tool/log nội bộ?"*
* **Điểm mới kỹ thuật (Novelty):**
  * **Pha 1 — Schema-Only / De-identified Skill Distillation:** Chỉ dùng metadata/API schema trừu tượng (hoặc dữ liệu giả lập hoàn toàn trong sandbox nội bộ) để trích xuất khung chiến lược (Hierarchical Memory kiểu `AMD` [`arXiv:2608.07169`]), hoặc chưng cất từ một mô hình OS lớn hơn chạy offline ban đêm (ví dụ 32B quantized distill xuống 4B/8B phục vụ realtime).
  * **Pha 2 — Channel-Aware Privacy RL (Internalizing Least-Privilege):** Áp dụng On-Policy RL/Preference Optimization (mở rộng hướng `PrivAct` [`arXiv:2602.13840`] và `Distilled-RL` [`arXiv:2607.17247`]) với hàm phạt rò rỉ dữ liệu tối thiểu đặc quyền (*data minimization*) trực tiếp trên **tham số gọi tool ($C_3$), bộ nhớ dùng chung ($C_5$) và log ($C_6$)** theo chuẩn `AgentLeak` — tức là agent chỉ được truyền đúng trường dữ liệu tối thiểu mà API cần, tự động lọc bỏ PII thừa.
* **Vì sao hợp lý cho bạn?**
  * Đánh trực diện vào nỗi sợ số 1 của doanh nghiệp (Data Governance & PII Leakage).
  * Dễ tạo bảng kết quả ấn tượng: OS LLM 4B/8B sau khi train theo phương pháp của bạn vừa tăng mạnh Task Success so với OS gốc, vừa có **Leakage Rate thấp vượt trội** so với cả các model lớn dùng zero-shot.
  * **Benchmark chuẩn:** `AgentLeak` (`arXiv:2602.11510`, 1.000 kịch bản Healthcare/Finance/Legal/Corporate) + `TAU-bench` / `AppWorld`.

---

### Hướng 3 (Khuyên dùng số 3): Context-Frugal Self-Hosted Agent (Giải Cứu Server Nhỏ Khỏi Phình Context & Kẹt Vòng Lặp)
* **Ý tưởng cốt lõi:** Tối ưu hóa tỉ lệ **Hiệu năng / Chi phí VRAM & Token** cho doanh nghiệp tự host OS LLM chạy khối lượng lớn tác vụ thường ngày trên kho công cụ lớn (hàng chục/trăm API hoặc MCP servers).
* **Điểm mới kỹ thuật (Novelty):**
  * Khắc phục đồng thời 2 bệnh của OS Agent trên server nhỏ: **Schema Context Bloat** (tốn 15k–55k token đầu vào khi dùng MCP/API catalog lớn) và **Multi-turn Stagnation / Single-step Wastefulness** (gọi từng hàm lẻ tẻ, lặp bước thừa).
  * Thiết kế cơ chế **Retrieve-Compress-Batch**: kết hợp định tuyến/lọc schema gọn nhẹ + huấn luyện OS LLM sinh kế hoạch gộp lệnh an toàn (programmatic/batched tool calls như hướng `smolagents` / `EffectWorld`) đi kèm phạt chống lặp `ProD` (`arXiv:2610.19439`), giúp xóa bỏ hiện tượng *"generality sinks"* (`arXiv:2602.22953`) khi đổi giao thức tool.
* **Vì sao hợp lý cho bạn?**
  * Rất thực dụng cho bài toán *"doanh nghiệp không có tiền mua server to"*: chứng minh một con `Qwen3-4B/8B` chạy trên **1 GPU 16GB–24GB duy nhất** vẫn phục vụ thông lượng cao, giảm 50%–70% token tiêu thụ mà độ chính xác tương đương cách chạy phung phí context.
  * **Benchmark chuẩn:** `BFCL v3`, `MCPAgentBench` (`arXiv:2512.24565`), `mcp-vs-cli-bench`, `AppWorld`.

*(Ghi chú mở rộng — **Hướng 4: Hybrid Local-Cloud Split Execution** tương tự hướng `PPRoute` [`arXiv:2604.15728`] / `DiSan` [`arXiv:2606.15335`]: Cho OS LLM local giữ toàn bộ dữ liệu nhạy cảm và chỉ gửi cấu trúc đã ẩn danh/mã hóa lên Cloud khi gặp bước suy luận quá khó. Tuy nhiên, nếu mục tiêu của nhóm bạn là **100% tự host không gọi bên thứ 3** thì Hướng 1, 2, 3 sẽ thuần nhất và thuyết phục hơn).*

---

## 3. So Sánh Nhanh Để Chốt Hướng Với Mentor

| Tiêu chí | Hướng 1: Policy & Effect-Aware OS Agent | Hướng 2: Privacy-Safe Adaptation & Least-Privilege | Hướng 3: Context-Frugal Agent cho Server nhỏ |
| :--- | :--- | :--- | :--- |
| **Câu chuyện chính (Claim)** | OS Agent tự host biết tuân thủ SOP, không tự ý phá dữ liệu, biết hỏi lại khi nhạy cảm | Huấn luyện & chạy OS Agent 100% không lộ dữ liệu ra ngoài và không rò rỉ kênh nội bộ | Chạy OS Agent mượt trên server rẻ (ít VRAM), cắt giảm bùng nổ context & vòng lặp thừa |
| **Độ khớp với ý Mentor** | **Rất cao** (Distillation/RL + Tác vụ nhạy cảm) | **Cực cao** (Trực diện bài toán bảo mật doanh nghiệp) | **Cao** (Trực diện bài toán ít tiền mua server to) |
| **Yêu cầu GPU** | Thấp–Trung bình (1–2 GPU 24–48GB) | Thấp–Trung bình (1–2 GPU 24–48GB) | Thấp (1 GPU 24GB là làm tốt) |
| **Độ khó kỹ thuật** | Vừa phải (verifier xác định, dễ code reward) | Khá (cần thiết kế pipeline ẩn danh + đo rò rỉ 7 kênh) | Vừa phải (thiên về tối ưu hệ thống + post-training) |
| **Tổ hợp kết hợp lý tưởng** | **Có thể gộp Hướng 1 + một phần Hướng 3** (vừa an toàn thao tác, vừa giảm bước thừa/token) | Đứng độc lập rất mạnh cho venue Security/NLP (ACL, EMNLP, CCS/USENIX/NeurIPS) | Mạnh cho track Efficient AI / Systems + Agents |

---

## 4. Lộ Trình Triển Khai Cụ Thể (Từng Bước Từ Giờ Đến Khi Có Paper)

1. **Giai đoạn 1 — Khóa câu chuyện & Chạy Chẩn Đoán (Tuần 1–2):**
   * Chốt 2 mô hình đại diện cho "server doanh nghiệp vừa túi tiền": **`Qwen3-4B`** và **`Qwen3-8B`** (có thể thêm `Llama-3.1-8B` hoặc `Phi-4-mini` để chứng minh phương pháp tổng quát cho nhiều họ model).
   * Chạy zero-shot + 1 baseline có sẵn (`ProD` hoặc `AMD`) trên **`CAREFUL-Bench` (BFCL multi-turn)** + **`TAU2-bench`** (nếu chọn Hướng 1) hoặc **`AgentLeak`** (nếu chọn Hướng 2).
   * Xuất bảng thống kê lỗi thực tế làm **Motivation Figure** ngay trang 1–2 của paper (ví dụ: *"OS LLM 4B/8B tuy gọi đúng cú pháp JSON tới X%, nhưng tự ý thực thi thao tác phá hủy Y% số ca và làm rò rỉ PII vào tool arguments Z% số ca"*).
2. **Giai đoạn 2 — Xây dựng Phương pháp Mới (Tuần 3–6):**
   * Phát triển thuật toán Post-training (ví dụ: **Effect/Policy-Gated On-Policy Distillation hoặc GRPO** với bộ chấm thưởng đa mục tiêu tự động từ sandbox, không cần tốn tiền API gọi GPT làm giám khảo).
3. **Giai đoạn 3 — Thực nghiệm Đối chứng & Ablation (Tuần 7–9):**
   * So sánh với: (1) OS Base model, (2) Prompting / Static Guardrail hints, (3) SFT Distillation chuẩn, (4) SOTA SLM Distillation/RL năm 2026 (`ProD` / `SDAR` / `AMD`), và (5) Tham chiếu với Closed Frontier (GPT / Claude / Gemini) để chỉ ra: *dù model nhỏ tự host chỉ 4B–8B, trên miền nghiệp vụ này nó đạt độ an toàn/tuân thủ cao hơn hoặc tương đương model lớn mà chi phí phần cứng chỉ 1 GPU và 0% dữ liệu ra ngoài.*
4. **Giai đoạn 4 — Đóng gói Bài viết (Tuần 10–12):**
   * Nhấn mạnh **Pareto Frontier 3 chiều**: **Task Success Rate** $\times$ **Safety / Privacy Compliance** $\times$ **On-Premise Cost (VRAM & Tokens)** — đây là biểu đồ thuyết phục nhất cho bài toán Enterprise OS LLM Agent.
