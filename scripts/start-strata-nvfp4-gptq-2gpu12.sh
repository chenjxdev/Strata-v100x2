#!/usr/bin/env bash
# 双卡配置：GPU1 当 stage0，GPU2 当 stage1（末 stage，跑 head + 草稿层，最重的一端）
#
#   ./start-strata-nvfp4-gptq-2gpu12.sh {start|stop|status}
#
# 配置: strata-nvfp4-gptq-2gpu-12.json
#   默认加载 Flash 专用控制向量，逐层投影第 4–44 层，强度 1.0。
#   单次 API 请求可传 experimental_speed_projection: false 关闭。
#   gpu: [1, 2]              nvidia-smi 索引（按 PCI bus id 升序），gpu_order=as_given
#                           -> 数组顺序就是 stage 顺序
#   layer_split: "24"        "24" 是后一张卡（CUDA1）的起始层号，不是每卡层数
#                           -> CUDA0 (GPU1) 跑层 0-23，CUDA1 (GPU2) 跑层 24-47 + head
#
# 当前卡位（2026-12-07，3x V100-SXM2-16GB）:
#   index 0 = 61c87c89 @ 01:00.0  PCIe Gen3 **x4**   功耗上限 145 W   ← 本配置不用
#   index 1 = 77608fd4 @ 03:00.0  PCIe Gen3 x16      功耗上限 180 W   → stage0 (层 0-23)
#   index 2 = 4fc0a4a3 @ 04:00.0  PCIe Gen3 x16      功耗上限 180 W   → stage1 (层 24-47 + head)
#
# 为什么把重的一端给 index 2：末 stage 要跑输出头 + 草稿层（每 token 一次
# 248,320x5,120 的巨 GEMM 加草稿头），是整条流水线最重的一端，所以给它 x16 + 180W。
#
# 已知硬件坑：4fc0a4a3 放在 03:00.0 时带负载会刷 PCIe 可纠正错误（实测 5 万~7 万个，
#   吞吐不受影响但物理层在劣化），放在 04:00.0 干净。换卡位后务必用
#   /home/chenjx/check-aer.sh 验收，别凭空闲计数判断。
set -uo pipefail

CFG="strata-nvfp4-gptq-2gpu-12"
BASE="/data/models/start-strata-nvfp4-gptq.sh"
PROFILE="${HOME}/.local/share/strata/install/$CFG.json"
SCRIPTS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

case "${1:-start}" in
  start)  exec "$BASE" start "$CFG" ;;
  stop)   exec python3 "$SCRIPTS_DIR/strata-profile-process.py" "$PROFILE" --stop ;;
  status) exec "$BASE" status "$CFG" ;;
  *) echo "用法: $0 {start|stop|status}" >&2; exit 2 ;;
esac
