# SPRINT 1 IMPLEMENTATION PLAN: Hạ Tầng Đa Server (`neptune` & `saturn`) & Hệ Thống Bash Pipeline

**Mục tiêu Sprint 1:** Xây dựng toàn bộ khung cấu hình YAML và hệ thống **Bash Scripts mô-đun hóa** để khi `git pull` lên hai server chỉ có dòng lệnh Bash (`neptune` — 1x H100, và `saturn` — 2x NVIDIA 6000), chỉ cần gõ **1 lệnh duy nhất** là tự động chạy thông suốt từ cài đặt, kiểm tra phần cứng, bật/tắt `vLLM`, chạy `Harbor` đến thu gọn kết quả.

---

## 1. Thiết Kế Nguyên Tắc "Tách Script Bước Lẻ + 1 Script Điều Phối Tổng"

Vì trên server không có VS Code/IDE, việc gộp tất cả vào một file bash khổng lồ duy nhất sẽ rất khó gỡ lỗi nếu 1 bước gặp trục trặc. Do đó, hệ thống script được chia làm **2 tầng rõ ràng**:

1. **Tầng Bước Lẻ (`scripts/steps/00_*.sh` $\to$ `05_*.sh`):** Mỗi file đảm nhiệm đúng **1 nhiệm vụ nguyên tử (atomic task)**, nhận tham số rõ ràng, có thể gọi lẻ trực tiếp trên terminal nếu muốn test riêng hoặc chạy lại 1 bước.
2. **Tầng Điều Phối Theo Server (`scripts/run_neptune.sh` & `scripts/run_saturn.sh`):** Đọc cấu hình riêng của từng server (`configs/servers/neptune.yaml` hoặc `saturn.yaml`), tự động nối chuỗi các script bước lẻ trong vòng lặp qua từng model, có cơ chế **checkpoint/resume** (nếu rớt mạng hoặc dừng ngang, chạy lại lệnh cũ sẽ tự bỏ qua các model đã xong và chạy tiếp model đang dở).

---

## 2. Danh Sách Các File Cần Hiện Thực Ở Sprint 1

### 2.1. Khung Python Hỗ Trợ Đọc Cấu Hình (`pyproject.toml` & `src/os_llm_agent/utils/`)
Bash thuần xử lý YAML phức tạp rất dễ lỗi cú pháp. Ta dùng một CLI Python siêu nhẹ (`python -m os_llm_agent.cli ...`) để xuất chuỗi cờ chuẩn xác cho Bash:
* **`pyproject.toml`:** Khai báo Python $\ge 3.11$, dependencies tối thiểu cho tầng điều khiển: `pyyaml`, `pydantic`, `httpx`, `rich`.
* **`src/os_llm_agent/utils/config_loader.py`:** Validate file `neptune.yaml`, `saturn.yaml`, và `model_registry.yaml` bằng Pydantic.
* **`src/os_llm_agent/utils/vllm_helper.py`:**
  * Hàm `build-vllm-args --server <neptune|saturn> --model <M1..M6>`: Tự động kiểm tra compute capability thực tế của GPU trên máy đang chạy (`sm90` trên H100 của `neptune`; `sm89` Ada hoặc `sm86` Ampere trên `saturn`) để chọn đúng checkpoint (ví dụ trên `sm86` Ampere không có FP8 phần cứng thì tự chuyển sang checkpoint `BF16` hoặc `AWQ-INT4` và bật `--disable-custom-all-reduce` nếu không có NVLink).
  * Hàm `wait-vllm-ready --port 8000 --timeout 900`: Poll `/health` và `/v1/models`, bắn thử 1 câu lệnh hoàn thành ngắn để chắc chắn engine sinh token bình thường trước khi giao cho Harbor.

### 2.2. Các File Cấu Hình Khai Báo (`configs/`)
1. **`configs/servers/neptune.yaml` (Server 1x H100):**
   * `server_name`: `"neptune"`
   * `gpu_count`: `1`, `tensor_parallel_size`: `1`, `gpu_memory_utilization`: `0.92`
   * `vllm_port`: `8000`
   * `default_models_queue`: `["M1_qwen4_35b_a3b", "M4_gpt_oss_120b", "M5_glm45_air"]`
2. **`configs/servers/saturn.yaml` (Server 2x NVIDIA 6000):**
   * `server_name`: `"saturn"`
   * `gpu_count`: `2`, `tensor_parallel_size`: `2`, `gpu_memory_utilization`: `0.90`
   * `vllm_port`: `8000`
   * `default_models_queue`: `["M2_qwen38_27b", "M3_qwen36_35b_a3b", "M6_llama33_70b"]`
3. **`configs/models/model_registry.yaml`:**
   * Lưu cho mỗi model: `hf_repo_fp8_or_native`, `hf_repo_bf16_or_awq_fallback`, `max_model_len` (`65536` hoặc `32768`), `supports_thinking_toggle` (`true/false`), `recommended_temp_thinking` (`0.6`), `recommended_temp_non_thinking` (`0.2`), `top_p` (`0.95`).
4. **`configs/benchmarks/`:**
   * `tb41_smoke3.txt`: 3 task CPU cơ bản dùng chung cho smoke test trên cả 2 máy.
   * `tb41_gpu_excluded.txt`: Danh sách tên các task đòi GPU trong TB 4.1 để truyền vào cờ `--exclude` của Harbor.
   * `tb21_dev30.txt`: Danh sách 30 task phân tầng của TB 2.1.
5. **`configs/baselines/official_leaderboard.yaml`:** Lưu cứng các điểm chuẩn đã công bố trên `tbench.ai` (TB 4.1 & TB 2.1) để module xuất báo cáo đối chiếu tự động.

---

### 2.3. Chi Tiết Từng Bash Script Trong `scripts/`

Tất cả các script đều bật `set -euo pipefail` và nạp `scripts/lib/common.sh`.

#### (A) `scripts/lib/common.sh`
* Cung cấp hàm `log_info`, `log_warn`, `log_error` ghi đồng thời ra màn hình và vào file `logs/pipeline_<server>_<date>.log`.
* Cung cấp `trap cleanup_on_exit EXIT INT TERM` đảm bảo nếu bạn bấm `Ctrl+C` hoặc script gặp lỗi bất ngờ, tiến trình `vLLM` ngầm không bị bỏ rơi chiếm chết VRAM của server.

#### (B) `scripts/steps/00_bootstrap.sh` *(Chạy 1 lần khi mới clone repo lên `neptune` / `saturn`)*
* Kiểm tra và cài `uv` vào `~/.local/bin` nếu chưa có.
* Tạo `.venv-vllm` (Python 3.12) $\to$ cài `vllm`, `huggingface_hub[cli]`, `hf_transfer`.
* Tạo `.venv-eval` (Python 3.12) $\to$ cài `pip install -e .` (package `os_llm_agent` của repo).
* Cài `uv tool install harbor` (hoặc nâng cấp bản mới nhất) và kiểm tra `harbor --help`.
* Tạo sẵn cây thư mục runtime: `logs/`, `.pids/`, `.checkpoints/`, `jobs/`, `results/exported/neptune/`, `results/exported/saturn/`.

#### (C) `scripts/steps/01_preflight.sh --server <neptune|saturn>`
* Chạy kiểm tra 5 điều kiện an toàn:
  1. Số lượng GPU và VRAM trống trên mỗi card khớp với profile server (ví dụ không có ai khác đang chiếm GPU trên `saturn`/`neptune`; nếu có thể chọn card cụ thể qua `CUDA_VISIBLE_DEVICES`).
  2. `HF_TOKEN` hợp lệ (cần cho các model có cổng cấp phép như Llama).
  3. Ổ cứng tại thư mục chứa `HF_HOME` và Docker root trống tối thiểu `150–200 GB`.
  4. `docker info` và `docker run --rm hello-world` hoạt động không cần `sudo`.
  5. Tính toán tự động `N_CONCURRENT` từ dung lượng System RAM trống (`floor(avail_ram_gb / 20)`, kẹp trong khoảng `[1, 4]`) và ghi ra `.pids/env_runtime.sh`.

#### (D) `scripts/steps/02_start_vllm.sh --server <neptune|saturn> --model <model_key>`
* Trước khi bật mới, gọi `04_stop_vllm.sh` để đảm bảo cổng `8000` và VRAM sạch 100%.
* Gọi `.venv-eval/bin/python -m os_llm_agent.cli build-vllm-cmd --server ... --model ...` để nhận câu lệnh `vllm serve` tối ưu nhất cho phần cứng máy đó.
* Kích hoạt `.venv-vllm` và chạy `nohup vllm serve ... > logs/vllm_${model_key}.log 2>&1 &`, lưu PID vào `.pids/vllm.pid` và lưu `SERVED_MODEL_ID` vào `.pids/current_model.env`.
* Chờ tối đa 15 phút (tải weights lần đầu có thể mất vài phút với `HF_HUB_ENABLE_HF_TRANSFER=1`) cho tới khi `wait-vllm-ready` báo `READY` kèm tốc độ sinh token thử nghiệm. Nếu process `vLLM` chết sớm (OOM hoặc thiếu driver), tự động in 40 dòng cuối của `logs/vllm_${model_key}.log` ra màn hình rồi dừng ngay.

#### (E) `scripts/steps/03_run_harbor.sh --server <...> --model <...> --suite <smoke|tb41_cpu|tb21_full|tb21_dev30> --agent <terminus-2|mini-swe-agent|custom> --thinking <on|off|default> --k <1|3|5>`
* Tạo mã định danh duy nhất `RUN_ID="${server}_${suite}_${agent}_${model_key}_think-${thinking}_k${k}"`.
* **Cơ chế Resume:** Kiểm tra nếu `.checkpoints/${RUN_ID}.done` đã tồn tại (và không truyền `--force`), tự động log `"SKIPPING (already completed): ${RUN_ID}"` và thoát thành công `0`.
* Thiết lập `OPENAI_API_BASE="http://127.0.0.1:${VLLM_PORT}/v1"`, `OPENAI_API_KEY="local-vllm"`.
* Xây dựng danh sách cờ cho `harbor run`:
  * Chọn `-d terminal-bench/terminal-bench@4.1.0` hoặc `-d terminal-bench/terminal-bench-2-1`.
  * Nếu `suite == tb41_cpu`: tự động đọc `configs/benchmarks/tb41_gpu_excluded.txt` nối thành các cờ `--exclude <task>`.
  * Nếu `suite == smoke` hoặc `tb21_dev30`: đọc danh sách task tương ứng nối thành các cờ `--task <task>`.
  * Nếu `thinking == on`: thêm `--extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'`; nếu `off`: truyền `false`.
  * Đặt `--n-concurrent ${N_CONCURRENT}` và `-k ${k}`.
* Ghi file `jobs/${RUN_ID}/run_manifest.json` (git commit, hostname, GPU model, start/end time, exact command).
* Khi `harbor run` kết thúc với exit code `0` và có đủ `result.json`, đánh dấu `touch .checkpoints/${RUN_ID}.done`.

#### (F) `scripts/steps/04_stop_vllm.sh`
* Đọc `.pids/vllm.pid`, gửi `SIGTERM` cho toàn bộ process group của `vLLM`, đợi 15 giây (nếu còn treo gửi `SIGKILL`).
* Poll `nvidia-smi` cho tới khi VRAM đang dùng giảm xuống `< 1024 MiB`.
* Chạy `docker container prune -f` để dọn sạch các container bài thi đã đóng, giải phóng dung lượng đĩa trước khi sang model kế tiếp.

#### (G) `scripts/steps/05_export_sync.sh --server <neptune|saturn>`
* Gọi module Python (xây hoàn chỉnh ở Sprint 2; ở Sprint 1 tạo bản khung cơ bản extract `result.json` tổng) để ghi tóm tắt kết quả chạy ra `results/exported/<server>/runs_index.json` và in bảng tổng kết đẹp mắt ngay trên terminal.

#### (H) Hai Script Điều Phối 1-Lệnh: `scripts/run_neptune.sh` & `scripts/run_saturn.sh`
Giao diện CLI thống nhất cho cả hai máy:
```bash
# Chạy kiểm tra toàn bộ luồng trong ~10 phút với model đầu tiên trong hàng đợi:
bash scripts/run_neptune.sh --mode smoke
bash scripts/run_saturn.sh  --mode smoke

# Chạy Pilot 1 model (k=1) trên toàn bộ 63 bài TB 4.1 + 89 bài TB 2.1:
bash scripts/run_neptune.sh --mode pilot
bash scripts/run_saturn.sh  --mode pilot

# Chạy Full Empirical Pha 1 (tự động duyệt hết hàng đợi 3 models của mỗi máy với k=3):
bash scripts/run_neptune.sh --mode phase1
bash scripts/run_saturn.sh  --mode phase1

# (Tùy chọn) Chỉ định chạy đúng 1 model cụ thể trong hàng đợi:
bash scripts/run_saturn.sh --mode phase1 --only-model M2_qwen38_27b
```

---

## 3. Kiểm Thử & Tiêu Chí Nghiệm Thu Sprint 1 (Definition of Done)

1. **Ở máy Local (Windows):**
   * Unit test kiểm tra bộ sinh lệnh `vLLM` (`tests/test_vllm_cmd_builder.py`) cho cả 3 trường hợp giả lập GPU: `H100 (sm90, TP=1)`, `RTX 6000 Ada (sm89, TP=2)`, và `RTX A6000 Ampere (sm86, TP=2)` đều xuất ra đúng checkpoint và đúng flags.
   * Tất cả file `.sh` được lưu chuẩn dòng mới **LF (`\n`)** (thêm `.gitattributes` ép `*.sh text eol=lf` để commit từ Windows pull sang Linux `saturn`/`neptune` không bao giờ bị lỗi `\r\n` `bad interpreter`!).
2. **Trên `neptune` & `saturn`:**
   * `git pull` $\to$ chạy `bash scripts/steps/00_bootstrap.sh` và `bash scripts/run_neptune.sh --mode smoke` / `bash scripts/run_saturn.sh --mode smoke` hoàn tất 100% không cần sửa tay dòng nào.
   * VRAM được giải phóng sạch sẽ về 0 sau khi script kết thúc; thư mục `jobs/` sinh ra đủ `result.json` và `agent/trajectory.json`.
