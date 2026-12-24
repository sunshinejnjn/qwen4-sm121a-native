# tests

QSA FP16 / FP8-per-token-head 插件与 vendor patch 的测试与诊断脚本。

- `local/` — 本机（GB10/SM121a）门控测试等：`test_local_gating.py`
  （验证 SM80+ 上不注入，15/15 全绿，2026-12-24）。
- `215/` — 215（SM75/SM89 混布）上的注入测试与锚点验证：
  `test_stage2_injection.py`（17/17 全绿）、`verify_stage2_anchors.py`、
  `test_fp8_pth.py` 等。

注意：`215/` 脚本依赖 215 的 vllm venv 与模型路径，直接在本机跑会失败；
它们是从 215 `/tmp/qsa-fp16/` 收拢存档的副本。
