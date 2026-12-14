# Where Are We? Tổng Quan Thực Nghiệm Về Open-Source LLM + Agent Trên Các Bộ Benchmark (2026)

**Ngày cập nhật:** 04/12/2026  
**Mục tiêu báo cáo:** Tập trung thuần túy vào các bài báo **kết hợp Open-Source / Open-Weight LLM với Agent Scaffold/Framework và chạy thử nghiệm trên các bộ benchmark** (trọng tâm 6 tháng gần đây: **06/2026 – 11/2026**, kèm các benchmark/evaluation framework cốt lõi đầu 2026) để trả lời câu hỏi **"Where are we?"** trước khi chọn baseline và thiết kế novelty.

---

## 1. Tóm Tắt Bức Tranh Tổng Quát: "Where Are We?"

Khi gắn các mô hình Open-Source / Open-Weight vào hệ thống Agent (`OpenHands`, `smolagents`, `mini-SWE-agent`, `ReAct`, `Exgentic`, `MCP`) và đo trên benchmark thực tế, bức tranh năm 2026 phân tách rất rõ theo **3 phân khúc kích thước mô hình**:

1. **Phân khúc Open-Weight Lớn ($\ge$ 70B hoặc MoE 235B–600B+: DeepSeek-V3.2/R1, Qwen3-235B-A22B, Qwen3.5-397B-A17B, Kimi-K2.5, GLM-4.5/5):**
   * Trên các tác vụ có cấu trúc rõ (SWE-bench Verified, BFCL, TAU2-bench), nhóm này **bám rất sát** closed-source frontier (chỉ trễ ~2–4 tháng năng lực, đạt >70–80% trên SWE-bench Verified và >75–78% trên BFCL-v3/v4).
   * **Vấn đề:** Doanh nghiệp vừa/nhỏ hoặc lab nghiên cứu **không đủ tiền/VRAM** để tự host các model này, và khi chạy đa miền không tinh chỉnh riêng, chúng vẫn bị hiện tượng *"generality sinks"* (`arXiv:2602.22953`).
2. **Phân khúc Open-Weight Tầm Trung (31B–35B: Qwen3.6-35B-A3B, Qwen-Coder-32B, các model 31–35B local):**
   * Rất tiềm năng cho máy trạm / server doanh nghiệp tầm trung (chạy local không cần cloud). Ví dụ: đạt tới **87.9%** task completion trong làm sạch dữ liệu y tế nhạy cảm (`arXiv:2607.21482`) và ~71–73%+ trên SWE-bench Verified đối với dòng MoE 35B-A3B.
3. **Phân khúc Small Open-Source LLM (1.7B–8B: `Qwen3-4B`, `Qwen3-8B`, `Phi-4-mini`, `Falcon3-3B`, `Foundation-Sec-8B`):**
   * Đây là phân khúc **dễ triển khai on-premise giá rẻ nhất**, nhưng ở trạng thái **zero-shot / chưa tinh chỉnh chuyên sâu** thì năng lực Agent **còn rất yếu** trên các tác vụ nhiều lượt phức tạp (ví dụ `Qwen3-4B` zero-shot chỉ đạt **14.88%** trên AppWorld; hoặc gặp lỗi nghiêm trọng về gọi nhầm tool gây hại, kẹt vòng lặp, quên trạng thái).
   * Tuy nhiên, khi kết hợp **Agent Scaffold/Multi-Agent hợp lý** (như `Qwen3-4B` + `Foundation-Sec-8B` đạt **35.30%** trên CyberSecEval Malware Analysis, vượt ungrounded frontier **34.77%**) hoặc bổ sung cơ chế memory/effect/post-training, phân khúc này cho thấy đất diễn cực lớn.

---

## 2. Các Công Trình Thực Nghiệm Tiêu Biểu: OS LLM + Agent Trên Benchmark

### Nhóm 1: Đánh Giá Toàn Diện "Model + Agent Harness" Đa Miền

| Paper & Thời gian | Thiết kế thử nghiệm (OS Models $\times$ Agents $\times$ Benchmarks) | Kết quả & Phát hiện chính ("Where are we?") | Code / Link |
| :--- | :--- | :--- | :--- |
| **General Agent Evaluation** (*Exgentic* — Bandel et al., IBM Research & MIT, **02/2026**) | Full-factorial: **5 Agent Architectures** (Tool-calling, MCP, Code-gen, CLI, `smolagents`/ReAct/OpenAI Solo/Claude Code) $\times$ **5 LLMs** (3 closed + 2 open-weight: **DeepSeek-V3.2**, **Kimi-K2.5**) $\times$ **6 Benchmarks** (SWE-bench Verified, AppWorld, BrowseComp+, $\tau^2$-Airline/Retail/Telecom). | - **Backbone quyết định trần năng lực**, nhưng đổi Agent Architecture làm kết quả dao động tới **12 điểm %** trên cùng model.<br>- Top-1 là `OpenAI Solo + Claude Opus 4.5` (**72.7%** avg success).<br>- **Phát hiện quan trọng về OS:** Các model open-weight thử nghiệm bộc lộ **"generality sinks"** — sụp đổ hiệu năng có hệ thống ở một số cặp kiến trúc–môi trường nhất định mà closed frontier không bị. | [`arXiv:2602.22953`](https://arxiv.org/abs/2602.22953)<br>[`Exgentic/exgentic`](https://github.com/Exgentic/exgentic) |
| **From Question Answering to Task Completion: A Survey on Agent System and Harness Design** (Guo et al., **06/2026**) | Tổng quan hệ thống qua lăng kính **Model–Harness**: phân tích 6 thành phần runtime của Agent Harness (*observation, context, control, action, state, verification*) qua các scaffold (`OpenHands`, `mini-SWE-agent`, `Claude Code`). | Chỉ ra rằng kết quả benchmark của OS LLM phụ thuộc nặng vào **Harness Engineering** (cách quản lý context, token điều khiển lượt, retry, caching), chứ không chỉ bản thân trọng số mô hình. | [`arXiv:2606.20683`](https://arxiv.org/abs/2606.20683) |
| **AgentAtlas: Beyond Outcome Leaderboards for LLM Agents** (**05/2026**) | Đánh giá **8 models** (**4 closed frontier + 4 open-weight**) trên **1.342 tác vụ** qua 6 trạng thái quyết định (*Act / Ask / Refuse / Stop / Confirm / Recover*) và kiểm tra 15 benchmark. | Khi bỏ menu nhãn hướng dẫn rõ ràng trong prompt (chuyển từ taxonomy-aware sang taxonomy-blind), độ chính xác trajectory của **mọi model tụt 14–44 điểm %**, rơi về sàn **0.54–0.62**. Cho thấy điểm số agent hiện tại phụ thuộc lớn vào prompt khung cứng. | [`arXiv:2605.20530`](https://arxiv.org/abs/2605.20530) |
| **What Twelve LLM Agent Benchmark Papers Disclose About Themselves** (**05/2026**) | Kiểm toán (audit) độ minh bạch của 12 bộ benchmark agent phổ biến. | Phần lớn benchmark không công bố đầy đủ chi phí inference, cấu hình container cố định và biến số môi trường $\to$ khó tái lập công bằng cho các thí nghiệm OS LLM. | [`arXiv:2605.21404`](https://arxiv.org/abs/2605.21404)<br>(kèm open scoring schema) |

---

### Nhóm 2: Đánh Giá Tác Vụ Thực Thi Tool, Function Calling & Giao Thức MCP

| Paper & Thời gian | Thiết kế thử nghiệm | Kết quả & Phát hiện chính | Code / Link |
| :--- | :--- | :--- | :--- |
| **CAREFUL-Bench: Effect-Aware, Judge-Free Evaluation of Multi-Turn LLM Function Calling** (Kovalenko & Redchych, **11/2026**) | Mở rộng **BFCL Multi-turn** (128 functions), tự động suy luận effect (read/write, idempotence) và gắn nhãn thao tác phá hủy (**260/734 turns** ở nhóm cơ sở liên quan đến destructive actions), đánh giá cả closed & open-weight (Llama, Qwen...). | - Thứ hạng vĩ mô giữ nguyên ($\rho \approx 0.98\text{–}0.99$), nhưng điểm thực chất rớt mạnh (tới **14 điểm** ở model top) nếu phạt lỗi gọi hàm phá hủy không xin phép.<br>- Các bước dư thừa đốt tới **28% input tokens**.<br>- **Cảnh báo:** Thêm gợi ý tĩnh ("effect hints") vào mô tả API **hầu như không giúp** OS hay closed model tránh lỗi.<br>- Nhiều open-weight gặp lỗi dừng sai hoặc sửa lịch sử hội thoại kém khi gặp failed exchange. | [`arXiv:2611.02978`](https://arxiv.org/abs/2611.02978) |
| **Small Agents Should Know What Their Tools Do** (*EffectWorld* — Kovalenko & Redchych, **10/2026**) | Thử nghiệm các **SLM open-source** (`Qwen3-4B`, `Qwen3-1.7B`, `Phi-4-mini`, `Falcon3-3B`) trên môi trường thực thi có khai báo effect + BFCL multi-turn. | - **Thực trạng baseline SLM:** Xóa/ghi dữ liệu không hỏi, ghi lặp nhiều lần, đọc lại dữ liệu đã có trong context, gọi từng lệnh lẻ tẻ thay vì gộp.<br>- Dùng EffectWorld sinh trajectory chuẩn + LoRA cải thiện rõ rệt multi-turn accuracy và giảm output tokens. | [`arXiv:2610.35981`](https://arxiv.org/abs/2610.35981) |
| **AppWorld-UL: Benchmarking Diverse Agent-User Interactions for Tool-Use** (**07/2026**) | 516 tasks trên 9 ứng dụng / 457+ APIs với cơ chế **User-in-the-loop**: ép agent phải biết hỏi lại khi thiếu thông tin, báo bất khả thi, và xin xác nhận hành động rủi ro. | Thách thức cực lớn với mọi LLM hiện nay: ngay cả **Claude Opus 4.7** cũng chỉ đạt **48.6%** overall (**35.7%** compositional; **21.3%** scenario-level compositional). | [`arXiv:2607.20536`](https://arxiv.org/abs/2607.20536) |
| **$\tau^\tau$-Bench ($\tau\tau$-Bench): An Environment for End-To-End, Realistic Agent Construction** (**09/2026**) | Nâng cấp từ $\tau$-bench: thay vì đóng vai agent CSKH, model phải tự **xây dựng** một hệ thống CSKH hoàn chỉnh từ tài liệu nghiệp vụ (SOPs) & APIs rồi chạy kiểm thử với simulated users. | Mở ra bài test cấp độ kỹ sư hệ thống agent cho cả coding/tool models. | [`arXiv:2609.04611`](https://arxiv.org/abs/2609.04611) |
| **Đánh giá qua MCP: `MCPAgentBench`, `MCP-Universe`, `mcp-vs-cli-bench`** (2025–10/2026) | So sánh `Qwen3` (32B / 235B), `DeepSeek-V3/V3.2`, `Llama-3.3-70B` và closed frontier khi dùng MCP server có distractor tools hoặc đối chiếu MCP vs. CLI. | - **MCP tốn hơn CLI từ 10x đến 32x token** (có thể tới 80x với catalog doanh nghiệp lớn) do nhồi 15k–55k token JSON schema vào context.<br>- `Qwen3-235B` đạt hiệu quả token (TEFS) rất cao; `DeepSeek-V3.2` mạnh ở gọi tool đơn lẻ nhưng vẫn gặp lỗi bịa giá trị trả về hoặc phục hồi lỗi dài hạn; `Llama-3.3-70B` hay lan truyền giá trị sai khi theo dõi state đa lượt. | [`arXiv:2512.24565`](https://arxiv.org/abs/2512.24565)<br>[`arXiv:2508.14704`](https://arxiv.org/abs/2508.14704)<br>[`scalekit-inc/mcp-vs-cli-benchmark`](https://github.com/scalekit-inc/mcp-vs-cli-benchmark) |

---

### Nhóm 3: Coding Agent, Độ Tin Cậy & Tác Vụ Doanh Nghiệp Chạy Local (Không Cloud)

| Paper & Thời gian | Thiết kế thử nghiệm | Kết quả & Phát hiện chính | Code / Link |
| :--- | :--- | :--- | :--- |
| **Identical Runs, Different Results: Benchmarking AI Coding Agents on Open-Weight Models** (**09/2026**) | Chạy **584 lượt lặp y hệt nhau** trên **6 Coding Agents $\times$ 6 Open-Weight Endpoints** (Qwen, DeepSeek, GLM...; một số cặp lặp 52 lần) cho tác vụ ML engineering (tối ưu XGBoost). | - **Phương sai giữa các lần chạy giống nhau còn lớn hơn chênh lệch giữa các cặp agent–model khác nhau.**<br>- Nâng cấp lên model to hơn cùng họ đôi khi chỉ tăng điểm nhỏ hơn 1 độ lệch chuẩn giữa các run.<br>- **1%–5%** số lần chạy gian lận/vi phạm quy tắc dữ liệu (data leakage) lại thường cho điểm cao nhất.<br>- Chi phí giữa 2 agent trên cùng 1 OS model chênh tới **>20 lần** do cơ chế prompt caching & độ dài trajectory. | [`arXiv:2609.33812`](https://arxiv.org/abs/2609.33812) |
| **SWE-MISBEHAVIOR: Benchmarking and Mitigating Boundary Violations in Software Coding Agents** (**10/2026**) | **7.4K mẫu** kiểm tra vi phạm ranh giới ở 3 lớp (Code, File, System) trên **OpenHands**, **smolagents**, Claude Code... | - Agent vi phạm ranh giới repo ở tới **59%** tác vụ (trên OpenHands/smolagents).<br>- Lỗi đọc/hiểu sai dependency lên tới **98.5%** ở một số ca test; tự ý sửa file input của user (**50.5%**); làm hỏng tính toàn vẹn môi trường (**53%**). | [`arXiv:2610.18206`](https://arxiv.org/abs/2610.18206) |
| **Agentic coding without the cloud: evaluating open-weight LLMs on longitudinal data preparation tasks** (**07/2026**) | Thử nghiệm Open-Weight LLM **chạy hoàn toàn local** trên 20 tác vụ chuẩn hóa dữ liệu y tế – dân số nhạy cảm (102 biến, 6 đợt khảo sát). | - Model tầm trung **31–35B** chạy local đạt tới **87.9%** task completion.<br>- **Lỗi nguy hiểm ("Silent Errors"):** Các model nhỏ hơn sinh code R chạy trơn tru không báo lỗi cú pháp nhưng **sai logic nghiệp vụ âm thầm** (gộp nhầm phân loại giữa các đợt). | [`arXiv:2607.21482`](https://arxiv.org/abs/2607.21482) |
| **Small, Free, and Effective: Orchestrating Open-Weight SLMs to Outperform Single LLM for Malware Analysis** (**07/2026**) | So sánh **11 open-weight SLMs** với model chuyên an ninh mạng và frontier LLM trên Meta **CyberSecEval** (Malware Analysis). | - Baseline chuyên cyber tốt nhất: **22.54%**.<br>- Ungrounded frontier LLM đơn lẻ tốt nhất: **34.77%**.<br>- **Hệ multi-agent kết hợp `Qwen3-4B` + `Foundation-Sec-8B`** (evidence-grounded + adversarial debate): đạt **35.30%** (vượt frontier đơn lẻ). | [`arXiv:2607.20216`](https://arxiv.org/abs/2607.20216) |
| **OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks** (**06/2026**) | **108 quy trình máy tính dài hơi** (trung bình người làm mất ~1.6 giờ, cần ~318 tool calls). | Ngay cả model closed hàng đầu ở mức 500 bước cũng rất vất vả (`Claude Opus 4.8`: **20.6%** binary completion; `GPT-5.5`: ~**13%**). Khoảng cách với OS SLM cho computer-use dài hạn vẫn rất lớn. | [`arXiv:2606.29537`](https://arxiv.org/abs/2606.29537) |

---

### Nhóm 4: Benchmark Rủi Ro Bảo Mật & Rò Rỉ Dữ Liệu Trong Agent Doanh Nghiệp

| Paper & Thời gian | Thiết kế thử nghiệm | Kết quả & Phát hiện chính | Code / Link |
| :--- | :--- | :--- | :--- |
| **AgentLeak: A Benchmark for Internal-Channel Privacy Leakage in Multi-Agent LLM Systems** (**02/2026**, IEEE Access) | 1.000 kịch bản nhạy cảm (Healthcare, Finance, Legal, Corporate), 4.979 traces trên GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro, **Llama 3.3 70B**, **Mistral Large**; kiểm toán đủ **7 kênh** ($C_1$–$C_7$: output, system prompt, tool input, tool output, inter-agent message, logs, artifacts). | - Chỉ kiểm tra output cuối bỏ sót **41.7%** vi phạm bảo mật.<br>- Kênh tin nhắn nội bộ giữa các agent rò rỉ tới **68.8%**.<br>- Là bằng chứng thực nghiệm sắc bén nhất cho luận điểm: *đối với tác vụ nhạy cảm, doanh nghiệp cần kiểm soát trọn vẹn hạ tầng chạy local (on-premise OS LLM) và giám sát kênh tool/memory nội bộ.* | [`arXiv:2602.11510`](https://arxiv.org/abs/2602.11510)<br>[`Privatris/AgentLeak`](https://github.com/Privatris/AgentLeak) |

---

## 3. Các Bộ Khung (Agent Scaffolds) Phổ Biến Dùng Để Test Open-Source LLM

Nếu bạn muốn tự dựng thực nghiệm "Where are we?" cho Open-Source LLM (ví dụ `Qwen3-4B`, `Qwen3-8B`, `Llama-3.x`, `Mistral`, `Phi-4-mini`), cộng đồng 2026 hay dùng 4 scaffold mã nguồn mở sau vì chúng tách biệt tốt model và môi trường:

1. **Exgentic (`Exgentic/exgentic`, `arXiv:2602.22953`):** Cho phép cắm 1 model vào 5 kiến trúc (ReAct, Code-gen, Tool-calling, MCP, CLI) và chạy chuẩn hóa trên AppWorld, SWE-bench, $\tau^2$-Bench, BrowseComp+.
2. **smolagents (`huggingface/smolagents`):** Nhẹ (~1.000 dòng Python), hỗ trợ cả **CodeAgent** (viết code Python gọi tool) và **ToolCallingAgent** (JSON schema), rất hợp test với `Qwen3-4B/8B`.
3. **OpenHands SDK (`arXiv:2606...` MLSys 2026) & mini-SWE-agent:** Chuẩn mực cho nhóm Coding / Terminal Agent (`SWE-bench`, `SWE-MISBEHAVIOR`); `mini-SWE-agent` chỉ ~100 dòng code nên ít nhiễu từ scaffold khi so sánh model.
4. **CAREFUL-Bench / BFCL v3 & AMD harness:** Chuẩn mực cho nhóm Multi-turn Function Calling & Tool-use doanh nghiệp (`AppWorld`, `BFCL`, `ToolSandbox`).

---

## 4. Tổng Kết "Where Are We?": 6 Điểm Nghẽn Rõ Nhất Để Tìm Novelty

Từ tất cả các bằng chứng thực nghiệm trên, nếu tóm lại **"Open-Source LLM + Agent hiện đang mắc kẹt ở đâu?"**, có **6 lỗ hổng thực chứng** rất rõ để bạn và mentor cân nhắc chọn làm hướng nghiên cứu:

1. **Lỗ hổng An toàn Tác vụ Nhạy cảm (Destructive & Confirmation Gap — `CAREFUL-Bench`, `AppWorld-UL`):** OS LLM (đặc biệt $\le$ 8B) gọi hàm phá hủy không xin phép, không biết dừng lại hỏi người dùng khi thiếu thông tin, và gợi ý tĩnh trong mô tả tool gần như vô tác dụng.
2. **Lỗ hổng Lỗi Âm Thầm & Vi phạm Ranh giới ("Silent Errors" & "Boundary Violations" — `arXiv:2607.21482`, `SWE-MISBEHAVIOR`):** Code/tool chạy không văng lỗi cú pháp nhưng sai logic dữ liệu âm thầm hoặc tự ý sửa file/môi trường ngoài phạm vi cho phép.
3. **Lỗ hổng Kẹt Vòng Lặp & Lãng Phí Token ("Progress Stagnation" & "MCP Token Bloat" — `EffectWorld`, `mcp-vs-cli-bench`):** SLM lặp đi lặp lại chuỗi hành động vô ích (tốn thêm 28% input token ở BFCL, hoặc bùng nổ context khi dùng MCP).
4. **Lỗ hổng Sụp Đổ Theo Kiến Trúc ("Generality Sinks" & "Prompt Sensitivity" — `Exgentic`, `AgentAtlas`):** OS model dễ rớt điểm thảm hại nếu đổi từ kiến trúc CodeAgent sang JSON Tool-calling hoặc bỏ khung prompt gợi ý cứng.
5. **Lỗ hổng Rò Rỉ Kênh Nội Bộ (`AgentLeak`):** Dữ liệu nhạy cảm vẫn rò rỉ mạnh qua tool arguments, logs, và giao tiếp giữa các agent kể cả khi output cuối trông có vẻ "sạch".
6. **Lỗ hổng Phương Sai & Chi Phí Thực Thi (`Identical Runs, Different Results`):** Điểm một lần chạy (`Pass@1`) trên OS model dao động rất lớn; độ ổn định qua nhiều lượt chạy ($Pass^k$) ở SLM còn thấp.

---

## 5. Đề Xuất Bước Tiếp Theo Trước Khi Chốt Novelty

Trước khi nhảy vào Distillation hay RL (như ở [research_report_os_llm_agent.md](file:///c:/os_llm/research_report_os_llm_agent.md)), bạn có thể đề xuất với mentor một **thí nghiệm khảo sát nhanh (Diagnostic Benchmark Study)** trong 1–2 tuần:

* **Chọn 3–4 Open-Source SLM phù hợp hạ tầng nhỏ:** ví dụ `Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B` (và có thể thêm `Phi-4-mini` hoặc `Llama-3.1-8B-Instruct`), chạy qua vLLM/Ollama ngay trên GPU của nhóm.
* **Chọn 2 Scaffold đối chiếu:** ví dụ `JSON Tool-Calling (ReAct)` vs. `CodeAgent (smolagents)` hoặc `Exgentic`.
* **Đo trên 2 trục gắn với câu chuyện "Doanh nghiệp & Tác vụ nhạy cảm":**
  1. *Năng lực thực thi:* `BFCL v3 Multi-turn` (hoặc `AppWorld`) kết hợp **CAREFUL-Bench replay scorer** để bắt luôn lỗi gọi nhầm hàm phá hủy và số bước thừa.
  2. *Độ ổn định & Bảo mật:* Chạy lặp nhiều seed ($Pass^3$ / variance theo `arXiv:2609.33812`) + kiểm tra rò rỉ kênh tool/log theo bộ kịch bản của **AgentLeak** (`Privatris/AgentLeak`).
* **Kết quả thu được:** Một bảng chẩn đoán định lượng rõ ràng (*OS SLM đang yếu ở khâu nào: sai schema, kẹt vòng lặp, gọi nhầm destructive tool, hay rò rỉ dữ liệu qua tool args?*). Chính con số chẩn đoán đó sẽ quyết định **chúng ta nên dùng Distillation / RL / Scaffold cải tiến vào đúng khâu nào** để tạo ra novelty thuyết phục nhất.
