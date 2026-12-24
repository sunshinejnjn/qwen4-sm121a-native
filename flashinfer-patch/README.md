# flashinfer-patch

QSA FP16 所需的 flashinfer vendor patch（flashinfer PR #11017 衍生），
以文件级形式集成在 repo 内，供部署到任意机器的 flashinfer site-packages。

## 目录

- `patched/` — 应覆盖到 flashinfer site-packages 的最终文件（包内相对路径保留）：
  - 修改的 5 个：`__init__.py`、`sparse.py`、`compilation_context.py`、
    `trace/templates/qsa.py`、`data/include/flashinfer/mma.cuh`
  - 新增的 5 个：`qsa_native.py`、`jit/qsa_native.py`、
    `data/csrc/qsa_native.cu`、`data/csrc/qsa_native_jit_binding.cu`、
    `data/include/flashinfer/attention/qsa_native.cuh`
- `orig-0.7.7/` — 被修改文件的 stock flashinfer 0.7.7 原件（回滚用）。
  新增文件无原件。

## 部署方法

```bash
# 1. 备份目标机现有文件（勿跳过）
# 2. 覆盖 patched/ 下所有文件到 site-packages/flashinfer/
#    例：本机 /home/jnjn/vllm/lib/python3.12/site-packages/flashinfer/
#        215  /home/jnjn/vllm-new/lib/python3.14/site-packages/flashinfer/
# 3. 回滚 = 用 orig-0.7.7/ 覆盖回被修改的 5 个文件并删除 5 个新增文件
```

已知差异：patched `sparse.py` 的 `_QSA_DEFAULT_MAJOR_VERSIONS = (8, 9, 12)`
（stock 0.7.7 为 `major not in (8, 9)`）——PR 基线带入的放宽，非收紧；
vLLM 在 SM100+（如 GB10）本就不路由 flashinfer QSA，无实际影响。

## 来源 diff

见 `../refs/flashinfer-11017.diff`（及 `vllm-75455.diff`，vllm 侧参考实现）。
