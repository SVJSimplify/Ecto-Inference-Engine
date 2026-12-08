#!/usr/bin/env bash
# Why isn't the GPU busy? Prints the GPUs, whether PyTorch sees them, and what the engine is doing.
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
echo "== GPUs"; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>&1 | head
echo "== PyTorch"; python3 -c "import torch;print('cuda:',torch.cuda.is_available(),'devices:',torch.cuda.device_count(),'torch',torch.__version__)" 2>&1 | tail -1
echo "== Engine"; curl -sf http://127.0.0.1:7432/v1/ecto/health >/dev/null && echo "running" || echo "NOT running"
echo "== Jobs"
curl -sf http://127.0.0.1:7432/v1/video/jobs | python3 -c "
import json,sys
for j in json.load(sys.stdin).get('jobs',[])[-5:]:
    print('-', j['id'], j['status'], '|', j.get('stage'), '| step', j.get('step'), '/', j.get('total_steps'))
    if j.get('error'): print('  error:', j['error'][-300:])
    for l in j.get('log_tail', [])[-8:]: print('  ', l[:200])
" 2>/dev/null || echo "(no job list)"
echo "== Worker processes"; ps aux | grep -E "video_runner|kaggle_worker|ecto serve" | grep -v grep | awk '{print $2, $11, $12, $13, $14}'
echo "== Engine log (last 25 lines)"; tail -25 ~/ecto_serve.log 2>/dev/null
