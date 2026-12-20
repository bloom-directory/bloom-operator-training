#!/usr/bin/env bash
# End-to-end Colab RL runner on an EXISTING Colab session (-s SESSION):
# 1. Starts rl_server.py on GPU with frozen 'ref' SFT adapter + batched generation
# 2. Opens SSH tunnel via ProxyCommand and runs host-side 4-worker parallel rl_driver.py against real Bloom 0.5.3
# 3. Saves and downloads the RL-improved adapter (chunked) to OUT_DIR
# NOTE: Do not run without explicit user approval.
set -euo pipefail

SESSION="${1:?Usage: colab_run_rl.sh <colab_session> <remote_sft_adapter_dir> <out_dir> [steps] [model]}"
REMOTE_ADAPTER="${2:?Usage: colab_run_rl.sh <colab_session> <remote_sft_adapter_dir> <out_dir> [steps] [model]}"
OUT_DIR="${3:?Usage: colab_run_rl.sh <colab_session> <remote_sft_adapter_dir> <out_dir> [steps] [model]}"
STEPS="${4:-40}"
MODEL="${5:-Qwen/Qwen3-14B}"
PORT="${RL_LOCAL_PORT:-8445}"
WORKERS="${RL_WORKERS:-4}"
MAX_TOKENS="${RL_MAX_TOKENS:-2048}"
MAX_LEN="${RL_MAX_LEN:-16384}"
BETA="${RL_BETA:-0.03}"
K="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
GYM_DIR="/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym"
PY="${RL_PYTHON:-python3}"

mkdir -p "$OUT_DIR"

TP=""
cleanup() {
  [ -n "$TP" ] && kill "$TP" 2>/dev/null || true
}
trap cleanup EXIT

echo "[1/5] Uploading RL server scripts to session $SESSION..."
tar -C "$GYM_DIR" -czf /tmp/rl_gym_scripts.tar.gz rl_server.py rl_grpo.py collect.py tasks.py env.py
colab upload -s "$SESSION" /tmp/rl_gym_scripts.tar.gz /content/rl_gym_scripts.tar.gz

cat > /tmp/colab_start_rl_server.py <<EOF
import os, subprocess, time, urllib.request
os.makedirs("/content/rl_scripts", exist_ok=True)
os.makedirs("/content/rl_out", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/rl_gym_scripts.tar.gz", "-C", "/content/rl_scripts"], check=True)
subprocess.run(["pkill", "-f", "rl_server.py"], check=False)
subprocess.run(["pkill", "-f", "vllm"], check=False)
time.sleep(3)

vram_mb = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
).strip().splitlines()[0])
vllm_url = ""
if vram_mb >= 75000:
    print(f"[colab_rl] VRAM={vram_mb} MiB >= 75GB: starting co-located vLLM on :8001 for ~10x faster rollouts", flush=True)
    vllm_log = open("/content/vllm_rl.log", "w")
    vllm_env = dict(os.environ, VLLM_ALLOW_RUNTIME_LORA_UPDATING="True")
    vp = subprocess.Popen(
        [
            "vllm", "serve", ${MODEL@Q},
            "--dtype", "bfloat16",
            "--served-model-name", "qwen3-14b-base",
            "--enable-lora", "--max-lora-rank", "32", "--max-loras", "2",
            "--host", "127.0.0.1", "--port", "8001",
            "--kv-cache-dtype", "fp8",
            "--max-model-len", "20480",
            "--max-num-seqs", "4",
            "--gpu-memory-utilization", "0.42",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "hermes",
            "--reasoning-parser", "qwen3",
        ],
        stdout=vllm_log, stderr=subprocess.STDOUT, start_new_session=True, env=vllm_env,
    )
    for _ in range(300):
        if vp.poll() is not None:
            raise SystemExit("vllm_rl died: " + open("/content/vllm_rl.log").read()[-2000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8001/v1/models", timeout=2).read()
            print("VLLM_RL_READY", flush=True)
            vllm_url = "http://127.0.0.1:8001"
            break
        except Exception:
            time.sleep(3)
    else:
        raise SystemExit("vllm_rl timeout: " + open("/content/vllm_rl.log").read()[-1500:])

log = open("/content/rl_server.log", "w")
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
cmd = [
    "python3", "/content/rl_scripts/rl_server.py",
    "--model", ${MODEL@Q},
    "--adapter", ${REMOTE_ADAPTER@Q},
    "--out", "/content/rl_out",
    "--host", "127.0.0.1",
    "--port", "8000",
    "--lr", "1.5e-5",
    "--beta", ${BETA@Q},
    "--max-len", ${MAX_LEN@Q},
]
if vllm_url:
    cmd += ["--vllm-url", vllm_url]
rp = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
for _ in range(200):
    if rp.poll() is not None:
        raise SystemExit("rl_server died: " + open("/content/rl_server.log").read()[-2500:])
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2).read()
        print("RL_SERVER_READY", flush=True)
        break
    except Exception:
        time.sleep(3)
else:
    raise SystemExit("rl_server failed to start: " + open("/content/rl_server.log").read()[-2000:])
EOF

echo "[2/5] Starting GPU rl_server.py on Colab..."
timeout 960 colab exec -s "$SESSION" -f /tmp/colab_start_rl_server.py --timeout 900

echo "[3/5] Opening SSH tunnel via ProxyCommand..."
sshok=0
for i in 1 2 3 4 5; do
  timeout 120 colab ssh --force -s "$SESSION" -i "$K" -- 'echo SSH_OK' 2>&1 | grep -q SSH_OK && { sshok=1; break; }
  sleep 15
done
[ "$sshok" = 1 ] || { echo "SSH_NEVER_READY"; exit 4; }

tun=0
for i in 1 2 3 4; do
  ssh -v -N -L "127.0.0.1:${PORT}:127.0.0.1:8000" -i "$K" \
    -o "ProxyCommand=colab ssh --proxy-mode --force -s $SESSION -i $K" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 -o ConnectTimeout=180 root@colab > "$OUT_DIR/rl_tunnel.log" 2>&1 &
  TP=$!
  for j in $(seq 1 40); do
    grep -q 'Entering interactive session' "$OUT_DIR/rl_tunnel.log" && { tun=1; break 2; }
    kill -0 "$TP" 2>/dev/null || break
    sleep 3
  done
  kill "$TP" 2>/dev/null || true
  sleep 10
done
[ "$tun" = 1 ] || { echo "TUNNEL_NEVER_UP"; exit 5; }

c=""
for i in $(seq 1 20); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/v1/models" || true)
  [ "$c" = 200 ] && break
  sleep 2
done
[ "$c" = 200 ] || { echo "RL_SERVER_HTTP=$c"; exit 6; }

cat > /tmp/colab_pack_rl_out.py <<'EOF'
import glob, os, subprocess
for f in glob.glob("/content/rl_part_*"):
    os.remove(f)
subprocess.run(["tar", "-C", "/content/rl_out/adapter", "-czf", "/content/rl_adapter_out.tar.gz", "."], check=True)
subprocess.run(["split", "-b", "8M", "/content/rl_adapter_out.tar.gz", "/content/rl_part_"], check=True)
parts = sorted(glob.glob("/content/rl_part_*"))
print("PARTS:" + " ".join(parts), flush=True)
EOF

cat > /tmp/colab_pack_rl_tar.py <<'EOF'
import subprocess
subprocess.run(["tar", "-C", "/content/rl_out/adapter", "-czf", "/content/rl_adapter_out.tar.gz", "."], check=True)
print("PACKED")
EOF
cat > /tmp/colab_sync_rl_ckpt.sh <<EOF
#!/usr/bin/env bash
set -euo pipefail
mkdir -p ${OUT_DIR@Q}/adapter
timeout 180 colab exec -s ${SESSION@Q} -f /tmp/colab_pack_rl_tar.py --timeout 150
if scp -i ${K@Q} \
  -o "ProxyCommand=colab ssh --proxy-mode --force -s ${SESSION@Q} -i ${K@Q}" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=120 \
  root@colab:/content/rl_adapter_out.tar.gz ${OUT_DIR@Q}/adapter.tar.gz; then
  tar -xzf ${OUT_DIR@Q}/adapter.tar.gz -C ${OUT_DIR@Q}/adapter
  echo "Synced RL adapter via scp (step=\${STEP:-final}) to ${OUT_DIR}/adapter"
  exit 0
fi
parts=\$(timeout 180 colab exec -s ${SESSION@Q} -f /tmp/colab_pack_rl_out.py --timeout 150 2>&1 | grep "^PARTS:" | tail -1 | sed 's/^PARTS://')
[ -n "\$parts" ] || { echo "NO_PARTS"; exit 1; }
rm -f ${OUT_DIR@Q}/rl_part_* ${OUT_DIR@Q}/adapter.tar.gz
for p in \$parts; do
  bn=\$(basename "\$p")
  for try in 1 2 3; do
    timeout 120 colab download -s ${SESSION@Q} "\$p" ${OUT_DIR@Q}/"\$bn" && break
    sleep 5
  done
done
cat ${OUT_DIR@Q}/rl_part_* > ${OUT_DIR@Q}/adapter.tar.gz
tar -xzf ${OUT_DIR@Q}/adapter.tar.gz -C ${OUT_DIR@Q}/adapter
echo "Synced RL adapter checkpoint (step=\${STEP:-final}) to ${OUT_DIR}/adapter"
EOF
chmod +x /tmp/colab_sync_rl_ckpt.sh

echo "[4/5] Running ${WORKERS}-worker parallel GRPO RL ($STEPS steps, max_tokens=${MAX_TOKENS})..."
FAM_ARG=()
[ -n "${RL_FAMILIES:-}" ] && FAM_ARG=(--families "$RL_FAMILIES")
"$PY" "$GYM_DIR/rl_driver.py" \
  --server-url "http://127.0.0.1:${PORT}" \
  --steps "$STEPS" \
  --group-size 4 \
  --workers "$WORKERS" \
  --max-turns 18 \
  --max-tokens "$MAX_TOKENS" \
  --temperature 0.7 \
  --checkpoint-every 10 \
  --checkpoint-cmd "/tmp/colab_sync_rl_ckpt.sh" \
  "${FAM_ARG[@]}" \
  --log "$OUT_DIR/rl_train.jsonl"

echo "[5/5] Saving and chunk-downloading final RL adapter..."
curl -sf -X POST "http://127.0.0.1:${PORT}/rl/save" -H "Content-Type: application/json" -d '{}'
STEP=final /tmp/colab_sync_rl_ckpt.sh
echo "DONE! RL adapter saved to $OUT_DIR/adapter"
