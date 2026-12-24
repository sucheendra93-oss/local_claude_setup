#!/usr/bin/env bash
# =============================================================================
# local-ai-setup.sh — one file that builds the whole local AI setup
#
#   Ubuntu 22.04/24.04 (NVIDIA GPU, also works inside WSL2) or macOS (Apple Silicon)
#
#   * llama.cpp (CUDA or Metal) in router mode with Qwen3.5-9B (fast) and,
#     if the machine is big enough, Qwen3.6-35B-A3B (smart)
#   * Open WebUI chat app on http://localhost:3000 (no login, this computer only)
#   * Connectors (MCP via mcpo): web fetch, Tavily web search, Notion (read-only),
#     files in one folder, a visible browser (Playwright), draw.io diagrams
#   * Automatic context compaction, a loading/reading status line, a skill
#
# Run:   bash local-ai-setup.sh
# Options (environment variables):
#   TAVILY_API_KEY=tvly-...   web search key (free at tavily.com); asked for if not set
#   WITH_35B=1 | WITH_35B=0   force the big model on/off (default: decided by memory)
#   FILES_DIR=~/LocalAI/files the one folder the AI may read and write
#   LLAMA_REF=5f754ea0e       llama.cpp commit to build (the tested one)
#   NO_START=1                install only, don't start and configure
# Re-runs are safe: finished steps are skipped.
#   bash local-ai-setup.sh configure   re-apply the Open WebUI settings (stack running)
#   bash local-ai-setup.sh notion      one-time Notion sign-in, then add that connector
# =============================================================================
set -euo pipefail

LLAMA_REF=${LLAMA_REF:-5f754ea0e}
OPENWEBUI_VERSION=0.14.3
MCPO_VERSION=0.0.23
NODE_VERSION=22
FILES_DIR=${FILES_DIR:-$HOME/LocalAI/files}
CFG_DIR=$HOME/.config/local-ai
BIN=$HOME/.local/bin
MODELS=$HOME/models
LOGS=$HOME/.cache/ai-logs

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!! %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mxx %s\033[0m\n' "$*"; exit 1; }

# ----------------------------------------------------------------------------- detect
OS=$(uname -s)
IS_WSL=0; grep -qi microsoft /proc/version 2>/dev/null && IS_WSL=1
case "$OS" in
  Linux)  command -v apt-get >/dev/null || die "This script supports Ubuntu/Debian (apt) on Linux.";;
  Darwin) [ "$(uname -m)" = arm64 ] || warn "Intel Mac: works, but slowly (no Metal speed-up for these models).";;
  *)      die "Unsupported OS: $OS";;
esac

detect_memory() {
  if [ "$OS" = Darwin ]; then
    RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 )); VRAM_GB=$RAM_GB   # unified memory
  else
    RAM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
    VRAM_GB=0
    if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
      VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
    fi
  fi
  if [ -z "${WITH_35B:-}" ]; then
    WITH_35B=0
    if [ "$OS" = Darwin ]; then [ "$RAM_GB" -ge 32 ] && WITH_35B=1
    else [ "$VRAM_GB" -ge 8 ] && [ "$RAM_GB" -ge 14 ] && WITH_35B=1; fi
  fi
  # How many MoE expert layers of the 35B stay in CPU RAM (NVIDIA only; 0 = all on GPU).
  NCMOE=0
  if [ "$OS" = Linux ]; then
    if   [ "$VRAM_GB" -ge 24 ]; then NCMOE=0
    elif [ "$VRAM_GB" -ge 16 ]; then NCMOE=12
    elif [ "$VRAM_GB" -ge 12 ]; then NCMOE=20
    else NCMOE=26; fi
  fi
  echo "Memory: RAM ${RAM_GB} GB, GPU ${VRAM_GB} GB -> 35B model: $([ "$WITH_35B" = 1 ] && echo yes || echo no)"
}

# ----------------------------------------------------------------------------- 1. system packages
install_prereqs() {
  say "1/9 System packages"
  if [ "$OS" = Darwin ]; then
    xcode-select -p >/dev/null 2>&1 || { xcode-select --install || true; die "Finish the Xcode Command Line Tools install, then run this script again."; }
    if ! command -v brew >/dev/null; then
      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
      eval "$(/opt/homebrew/bin/brew shellenv 2>/dev/null || /usr/local/bin/brew shellenv)"
    fi
    brew install cmake git curl python@3.11
  else
    sudo apt-get update
    sudo apt-get install -y build-essential cmake git curl ca-certificates python3 python3-venv libcurl4-openssl-dev xdg-utils
  fi
  if ! command -v uv >/dev/null && [ ! -x "$BIN/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$BIN:$PATH"
}

# ----------------------------------------------------------------------------- 2. CUDA (Linux + NVIDIA)
install_cuda() {
  [ "$OS" = Linux ] || return 0
  if [ "$VRAM_GB" = 0 ]; then
    warn "No working NVIDIA GPU (nvidia-smi). llama.cpp will be built for CPU only: slow."
    [ "$IS_WSL" = 0 ] && warn "On Ubuntu desktop install the driver first: sudo ubuntu-drivers install && reboot"
    return 0
  fi
  if command -v nvcc >/dev/null || [ -x /usr/local/cuda/bin/nvcc ]; then echo "CUDA toolkit already installed."; return 0; fi
  say "2/9 CUDA toolkit (only the toolkit: the GPU driver stays as it is)"
  . /etc/os-release
  local repo
  if [ "$IS_WSL" = 1 ]; then repo=wsl-ubuntu; else repo="ubuntu${VERSION_ID//./}"; fi
  local tmp; tmp=$(mktemp -d)
  curl -fsSL -o "$tmp/keyring.deb" "https://developer.download.nvidia.com/compute/cuda/repos/$repo/x86_64/cuda-keyring_1.1-1_all.deb"
  sudo dpkg -i "$tmp/keyring.deb"
  sudo apt-get update
  sudo apt-get install -y cuda-toolkit-12-9   # toolkit only; never the driver (in WSL the Windows driver is used)
}

# ----------------------------------------------------------------------------- 3. llama.cpp
build_llama() {
  say "3/9 llama.cpp ($LLAMA_REF)"
  if [ ! -d "$HOME/llama.cpp/.git" ]; then git clone https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"; fi
  cd "$HOME/llama.cpp"
  git fetch --quiet origin
  git checkout --quiet "$LLAMA_REF"
  if [ -x build/bin/llama-server ] && [ "$(cat build/.built-ref 2>/dev/null)" = "$LLAMA_REF" ]; then
    echo "Already built."; cd - >/dev/null; return 0
  fi
  local flags=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON)
  if [ "$OS" = Linux ] && [ "$VRAM_GB" != 0 ]; then
    export PATH=/usr/local/cuda/bin:$PATH
    local arch; arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
    flags+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$arch")   # e.g. 75 = RTX 20xx, 86 = RTX 30xx, 89 = RTX 40xx
  fi
  cmake -B build "${flags[@]}"
  cmake --build build --config Release -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)" --target llama-server llama-cli
  echo "$LLAMA_REF" > build/.built-ref
  cd - >/dev/null
}

# ----------------------------------------------------------------------------- 4. models
download_models() {
  say "4/9 Models (into ~/models; the big one is ~13.7 GB)"
  mkdir -p "$MODELS"
  get() { [ -s "$MODELS/$2" ] && { echo "Have $2"; return 0; }
          "$BIN/uvx" --from 'huggingface_hub[hf_xet]' hf download "$1" "$2" --local-dir "$MODELS"; }
  get unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf
  [ "$WITH_35B" = 1 ] && get unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-IQ3_S.gguf
  rm -rf "$MODELS/.cache"
}

# ----------------------------------------------------------------------------- 5. Python tools
install_python_tools() {
  say "5/9 Open WebUI, mcpo, fetch connector"
  "$BIN/uv" tool install --python 3.11 "open-webui==$OPENWEBUI_VERSION" || "$BIN/uv" tool upgrade open-webui
  "$BIN/uv" tool install "mcpo==$MCPO_VERSION" || true
  "$BIN/uv" tool install mcp-server-fetch || true
}

# ----------------------------------------------------------------------------- 6. Node tools
install_node_tools() {
  say "6/9 Node.js $NODE_VERSION and the MCP connectors"
  export NVM_DIR="$HOME/.nvm"
  [ -s "$NVM_DIR/nvm.sh" ] || curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
  set +u; . "$NVM_DIR/nvm.sh"; nvm install "$NODE_VERSION" >/dev/null; nvm alias default "$NODE_VERSION" >/dev/null; set -u
  npm install -g tavily-mcp@0.2.22 mcp-remote@0.18.3 @modelcontextprotocol/server-filesystem@1.0.0 \
                 @playwright/mcp@0.0.88 @drawio/mcp@1.15.3
  # A browser for the browser connector: Google Chrome if present, else Playwright's Chromium.
  if [ "$OS" = Darwin ] && [ -d "/Applications/Google Chrome.app" ]; then :
  elif [ -x /opt/google/chrome/chrome ]; then :
  else
    # Use the Playwright bundled with the connector, so the browser version matches it.
    local pw; pw="$(npm root -g)/@playwright/mcp/node_modules/playwright/cli.js"
    if [ "$OS" = Linux ]; then node "$pw" install --with-deps chromium; else node "$pw" install chromium; fi
  fi
}

# ----------------------------------------------------------------------------- 7. helper scripts
write_helpers() {
  say "7/9 Launchers, allow-lists and start scripts"
  mkdir -p "$BIN" "$CFG_DIR" "$FILES_DIR" "$LOGS"
  cat > "$CFG_DIR/env" <<EOF
# Settings read by the local AI launchers (written by local-ai-setup.sh)
FILES_DIR="$FILES_DIR"
NCMOE=$NCMOE
EOF

  # --- mcp-allow: expose only allow-listed tools of a stdio MCP server -------------
  cat > "$BIN/mcp-allow" <<'PYEOF'
#!/usr/bin/env python3
"""mcp-allow: wrap a stdio MCP server and expose only an allow-list of its tools.

Usage: mcp-allow [--max-chars N] [--drop-param NAME ...] ALLOWFILE -- command [args...]
ALLOWFILE has one tool name per line (# comments allowed).
Tools not on the list are hidden from tools/list and refused on tools/call.
--max-chars N    cut each text result to N characters, with a note.
--drop-param P   hide input parameter P from every tool.
"""
import json, subprocess, sys, threading

def simplify(o):
    """Drop regex 'pattern' and 'format' keys: llama.cpp's tool grammar can't compile some."""
    if isinstance(o, dict):
        return {k: simplify(v) for k, v in o.items()
                if not (k in ("pattern", "format") and isinstance(v, str))}
    if isinstance(o, list):
        return [simplify(x) for x in o]
    return o

def load_allow(path):
    with open(path) as f:
        return {l.split("#")[0].strip() for l in f if l.split("#")[0].strip()}

CUT_NOTE = ("\n\n[Cut here: the full result was {n} characters, too long to show. "
            "To read a specific part, search the page with browser_find (a word or phrase), "
            "or call browser_snapshot with a smaller depth.]")

def main():
    args = sys.argv[1:]
    if "--" not in args:
        sys.exit(__doc__)
    i = args.index("--")
    opts, cmd = args[:i], args[i + 1:]
    max_chars, drop, rest, j = 0, set(), [], 0
    while j < len(opts):
        if opts[j] == "--max-chars":
            max_chars = int(opts[j + 1]); j += 2
        elif opts[j] == "--drop-param":
            drop.add(opts[j + 1]); j += 2
        else:
            rest.append(opts[j]); j += 1
    allow = load_allow(rest[0])
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    list_ids, call_ids = set(), set()
    out_lock = threading.Lock()

    def send_up(obj):
        with out_lock:
            sys.stdout.buffer.write((json.dumps(obj) + "\n").encode())
            sys.stdout.buffer.flush()

    def from_client():
        for raw in sys.stdin.buffer:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                child.stdin.write(raw); child.stdin.flush(); continue
            if isinstance(msg, dict):
                m = msg.get("method")
                if m == "tools/list" and "id" in msg:
                    list_ids.add(msg["id"])
                elif m == "tools/call":
                    params = msg.get("params") or {}
                    name = params.get("name")
                    if name not in allow:
                        send_up({"jsonrpc": "2.0", "id": msg.get("id"),
                                 "error": {"code": -32601, "message": f"Tool '{name}' is not allowed"}})
                        continue
                    if drop and isinstance(params.get("arguments"), dict):
                        for p in drop:
                            params["arguments"].pop(p, None)
                        line = json.dumps(msg).encode()
                    if "id" in msg:
                        call_ids.add(msg["id"])
            child.stdin.write(line + b"\n"); child.stdin.flush()
        child.stdin.close()

    threading.Thread(target=from_client, daemon=True).start()

    for raw in child.stdout:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if isinstance(msg, dict) and msg.get("id") in list_ids and "result" in msg:
            list_ids.discard(msg["id"])
            kept = [t for t in msg["result"].get("tools") or [] if t.get("name") in allow]
            for t in kept:
                if "inputSchema" in t:
                    s = simplify(t["inputSchema"])
                    props = s.get("properties")
                    if drop and isinstance(props, dict):
                        for p in drop:
                            props.pop(p, None)
                        if isinstance(s.get("required"), list):
                            s["required"] = [r for r in s["required"] if r not in drop]
                    t["inputSchema"] = s
            msg["result"]["tools"] = kept
        elif isinstance(msg, dict) and msg.get("id") in call_ids:
            call_ids.discard(msg["id"])
            res = msg.get("result")
            if max_chars and isinstance(res, dict):
                for c in res.get("content") or []:
                    if c.get("type") == "text" and len(c.get("text", "")) > max_chars:
                        n = len(c["text"])
                        c["text"] = c["text"][:max_chars] + CUT_NOTE.format(n=n)
        send_up(msg)
    sys.exit(child.wait())

if __name__ == "__main__":
    main()
PYEOF

  # --- launchers --------------------------------------------------------------------
  cat > "$BIN/tavily-mcp-run" <<'EOF'
#!/bin/bash
# Tavily web search; the key is in ~/.search-key (export TAVILY_API_KEY=...)
source ~/.search-key
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh" >/dev/null
exec tavily-mcp
EOF
  cat > "$BIN/notion-hosted-run" <<'EOF'
#!/bin/bash
# Notion's hosted MCP via mcp-remote, filtered to ~/.notion-allowed-tools (read-only).
# Sign-in is stored in ~/.mcp-auth (run notion-signin once).
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh" >/dev/null
exec python3 ~/.local/bin/mcp-allow ~/.notion-allowed-tools -- mcp-remote https://mcp.notion.com/mcp 3334
EOF
  cat > "$BIN/notion-signin" <<'EOF'
#!/bin/bash
# One-time Notion sign-in: opens Notion in your browser; pick the workspace and allow.
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh" >/dev/null
exec mcp-remote-client https://mcp.notion.com/mcp 3334
EOF
  cat > "$BIN/files-mcp-run" <<'EOF'
#!/bin/bash
# Filesystem MCP limited to one folder (FILES_DIR in ~/.config/local-ai/env).
source ~/.config/local-ai/env
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh" >/dev/null
exec mcp-server-filesystem "$FILES_DIR"
EOF
  cat > "$BIN/playwright-mcp-run" <<'EOF'
#!/bin/bash
# Browser connector: fresh profile each session (no saved logins), visible window.
# BROWSER_HIDDEN=1 ~/start-ai.sh runs it hidden.
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh" >/dev/null
[ "$(uname -s)" = Linux ] && export DISPLAY=${DISPLAY:-:0}
mkdir -p ~/.cache/playwright-mcp
BROWSER=chromium
{ [ -x /opt/google/chrome/chrome ] || [ -d "/Applications/Google Chrome.app" ]; } && BROWSER=chrome
MODE=()
[ -n "${BROWSER_HIDDEN:-}" ] && MODE=(--headless)
exec playwright-mcp "${MODE[@]}" --isolated --browser "$BROWSER" --output-dir ~/.cache/playwright-mcp "$@"
EOF
  cat > "$BIN/drawio-mcp-run" <<'EOF'
#!/bin/bash
# draw.io's official MCP. Diagrams open in the default browser.
# Inside WSL a shim sends them to the Windows browser. DRAWIO_BROWSER=off: link only.
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh" >/dev/null
grep -qi microsoft /proc/version 2>/dev/null && export PATH="$HOME/.local/share/drawio-shim:$PATH"
exec drawio-mcp "$@"
EOF
  if [ "$IS_WSL" = 1 ]; then
    mkdir -p "$HOME/.local/share/drawio-shim"
    cat > "$HOME/.local/share/drawio-shim/xdg-open" <<'EOF'
#!/bin/bash
# WSL only: open a draw.io link in the Windows default browser. The diagram is in the
# URL's #fragment, which "cmd start" would cut, so go through a small redirect page.
win_tmp=$(wslpath "$(cmd.exe /c 'echo %TEMP%' 2>/dev/null | tr -d '\r')")
name="drawio-$(date +%s%N).html"
python3 - "$1" > "$win_tmp/$name" <<'PY'
import json, sys
u = json.dumps(sys.argv[1]).replace("</", "<\\/")
print('<!DOCTYPE html><html><head><meta charset="utf-8"><title>draw.io</title></head>'
      f'<body>Opening draw.io...<script>window.location.replace({u});</script></body></html>')
PY
cd /mnt/c && cmd.exe /c start "" "$(wslpath -w "$win_tmp/$name")" >/dev/null 2>&1
( sleep 60; rm -f "$win_tmp/$name" ) >/dev/null 2>&1 &
EOF
    chmod +x "$HOME/.local/share/drawio-shim/xdg-open"
  fi

  # --- allow-lists --------------------------------------------------------------------
  printf '%s\n' '# Notion tools the model may use (read-only). Restart after editing.' notion-search notion-fetch \
    '# notion-query-data-sources   # reads database rows; adds ~4.8k tokens to every message' > "$HOME/.notion-allowed-tools"
  printf '%s\n' tavily_search tavily_extract > "$HOME/.tavily-allowed-tools"
  printf '%s\n' '# Filesystem tools, all limited to FILES_DIR.' list_directory directory_tree search_files \
    read_text_file read_multiple_files write_file edit_file create_directory > "$HOME/.files-allowed-tools"
  printf '%s\n' '# Reading and simple interaction only. Left out on purpose: browser_evaluate,' \
    '# browser_run_code_unsafe, browser_file_upload, browser_drop, browser_network_*, browser_take_screenshot.' \
    browser_navigate browser_navigate_back browser_snapshot browser_find browser_click browser_type \
    browser_press_key browser_select_option browser_wait_for browser_tabs browser_close > "$HOME/.browser-allowed-tools"
  printf '%s\n' '# Left out: create_drawio_file, list_pages, get_page, set_page (read/write files anywhere).' \
    open_drawio_mermaid open_drawio_xml open_drawio_csv get_drawio_reference search_shapes > "$HOME/.drawio-allowed-tools"

  # --- start-models.sh: llama-server router over every .gguf in ~/models ---------------
  cat > "$HOME/start-models.sh" <<'EOF'
#!/bin/bash
# llama-server in router mode: every .gguf in ~/models is a model in the picker.
# Only one model is loaded at a time. CTX=32768 ~/start-models.sh for a smaller context.
# Per-model overrides: ~/models/settings.ini (same format as ~/.cache/models.ini).
source ~/.config/local-ai/env
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
CTX=${CTX:-65536}
PRESET=~/.cache/models.ini; mkdir -p ~/.cache
python3 - "$CTX" "$PRESET" "$NCMOE" <<'PY'
import os, sys, glob
ctx, preset, ncmoe = sys.argv[1:4]
home = os.path.expanduser("~")
KNOWN = {
    "Qwen3.5-9B-Q4_K_M.gguf": ("Qwen3.5-9B-fast", {"reasoning": "off"}),
    "Qwen3.6-35B-A3B-UD-IQ3_S.gguf": ("Qwen3.6-35B-A3B-smart", {"n-cpu-moe": ncmoe} if ncmoe != "0" else {}),
}
lines = ["version = 1", "", "[*]", f"c = {ctx}", "n-gpu-layers = 99", "flash-attn = on",
         "cache-type-k = q8_0", "cache-type-v = q8_0", "jinja = true", ""]
names = []
for path in sorted(glob.glob(f"{home}/models/*.gguf")):
    fn = os.path.basename(path)
    if fn.startswith("mmproj"):
        continue
    name, extra = KNOWN.get(fn, (fn[:-5], {}))
    lines += [f"[{name}]", f"model = {path}"] + [f"{k} = {v}" for k, v in extra.items()] + [""]
    names.append(name)
user = f"{home}/models/settings.ini"
if os.path.exists(user):
    lines += ["; from ~/models/settings.ini", open(user).read()]
open(preset, "w").write("\n".join(lines))
print("Models in the picker:", ", ".join(names))
PY
exec ~/llama.cpp/build/bin/llama-server --models-preset "$PRESET" --models-max 1 --host 127.0.0.1 --port 8080
EOF

  # --- start-ai.sh: models + connectors + Open WebUI ----------------------------------
  cat > "$HOME/start-ai.sh" <<'EOF'
#!/bin/bash
# Start the local AI: models (:8080), connectors (:8000), Open WebUI (:3000 <- open this).
# Ctrl+C stops all three. Logs: ~/.cache/ai-logs
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
LOGS=~/.cache/ai-logs; mkdir -p "$LOGS"
pkill -f 'llama.cpp/build/bin/llama-server' 2>/dev/null
pkill -f 'mcpo --host' 2>/dev/null
pkill -f 'open-webui serve' 2>/dev/null
sleep 1
cleanup() { echo; echo "Stopping..."; kill $(jobs -p) 2>/dev/null; wait 2>/dev/null; echo "Stopped."; }
trap cleanup INT TERM EXIT
echo "Starting models (log: $LOGS/models.log)"
~/start-models.sh > "$LOGS/models.log" 2>&1 &
echo "Starting connectors (log: $LOGS/mcpo.log)"
mcpo --host 127.0.0.1 --port 8000 --config ~/mcpo.json > "$LOGS/mcpo.log" 2>&1 &
echo "Starting Open WebUI (log: $LOGS/webui.log)"
mkdir -p ~/.open-webui && cd ~/.open-webui
DATA_DIR=~/.open-webui WEBUI_AUTH=False ENABLE_OLLAMA_API=False \
OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=local \
ENABLE_CODE_INTERPRETER=True CODE_INTERPRETER_ENGINE=pyodide ENABLE_CODE_EXECUTION=True \
ANONYMIZED_TELEMETRY=False DO_NOT_TRACK=True SCARF_NO_ANALYTICS=True \
  open-webui serve --host 127.0.0.1 --port 3000 > "$LOGS/webui.log" 2>&1 &
for _ in $(seq 1 180); do curl -s -o /dev/null localhost:3000/health && break; sleep 2; done
echo; echo "Ready: open http://localhost:3000   (Ctrl+C here stops everything)"
wait
EOF
  chmod +x "$BIN"/mcp-allow "$BIN"/*-run "$BIN/notion-signin" "$HOME/start-models.sh" "$HOME/start-ai.sh"
}

# ----------------------------------------------------------------------------- 8. connectors config
write_mcpo_json() {
  say "8/9 Connectors (~/mcpo.json)"
  if [ -z "${TAVILY_API_KEY:-}" ] && [ ! -s "$HOME/.search-key" ] && [ -t 0 ]; then
    read -r -s -p "Tavily API key for web search (Enter to skip): " TAVILY_API_KEY || true; echo
  fi
  if [ -n "${TAVILY_API_KEY:-}" ]; then
    ( umask 077; printf 'export TAVILY_API_KEY=%q\n' "$TAVILY_API_KEY" > "$HOME/.search-key" )
  fi
  python3 - <<'PY'
import json, os
h = os.path.expanduser("~"); b = f"{h}/.local/bin"
allow = lambda lst, run, *opt: {"command": "python3", "args": [f"{b}/mcp-allow", *opt, f"{h}/{lst}", "--", f"{b}/{run}"]}
s = {"fetch": {"command": f"{b}/mcp-server-fetch", "args": []}}
if os.path.exists(f"{h}/.search-key"):
    s["tavily"] = allow(".tavily-allowed-tools", "tavily-mcp-run")
# Notion only after its one-time sign-in (bash local-ai-setup.sh notion): unsigned, it
# would wait for a browser sign-in and hold up the other connectors.
import glob
if glob.glob(f"{h}/.mcp-auth/**/*_tokens.json", recursive=True):
    s["notion"] = {"command": f"{b}/notion-hosted-run", "args": []}
s["files"] = allow(".files-allowed-tools", "files-mcp-run")
s["browser"] = allow(".browser-allowed-tools", "playwright-mcp-run", "--max-chars", "24000", "--drop-param", "filename")
s["drawio"] = allow(".drawio-allowed-tools", "drawio-mcp-run")
json.dump({"mcpServers": s}, open(f"{h}/mcpo.json", "w"), indent=2)
print("Connectors:", ", ".join(s))
PY
}

# ----------------------------------------------------------------------------- 9. start + configure
start_stack() {
  say "9/9 Starting everything"
  if curl -s -o /dev/null localhost:3000/health; then echo "Already running."; return 0; fi
  nohup "$HOME/start-ai.sh" > "$LOGS/start-ai.log" 2>&1 &
  for _ in $(seq 1 240); do curl -s -o /dev/null localhost:3000/health && break; sleep 2; done
  curl -s -o /dev/null localhost:3000/health || die "Open WebUI did not start; see $LOGS/webui.log"
  for _ in $(seq 1 60); do curl -sf -o /dev/null localhost:8000/drawio/openapi.json && break; sleep 2; done
}

configure_webui() {
  say "Applying Open WebUI settings (models, connectors, compaction, status line, skill)"
  source "$CFG_DIR/env"
  FILES_DIR="$FILES_DIR" python3 - <<'PY'
import json, os, urllib.request

B = "http://127.0.0.1:3000"
def call(method, path, body=None, token=None):
    req = urllib.request.Request(B + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]

# No-login mode: signing in with empty details returns the admin's token.
st, d = call("POST", "/api/v1/auths/signin", {"email": "", "password": ""})
assert st == 200, f"sign-in failed: {d}"
T = d["token"]
files_dir = os.environ["FILES_DIR"]
h = os.path.expanduser("~")

# 1. Connectors (tool servers from ~/mcpo.json)
names = {"notion": "Notion (read-only)", "tavily": "Web search (Tavily)", "fetch": "Read a web page",
         "files": f"Files in {files_dir}", "browser": "Browser (Playwright)", "drawio": "Diagrams (draw.io)"}
servers = list(json.load(open(f"{h}/mcpo.json"))["mcpServers"])
conns = [{"type": "openapi", "url": f"http://127.0.0.1:8000/{k}", "path": "openapi.json", "auth_type": "none",
          "key": "", "config": {"enable": True}, "info": {"id": k, "name": names.get(k, k), "description": names.get(k, k)}}
         for k in servers]
print("connectors", call("POST", "/api/v1/configs/tool_servers", {"TOOL_SERVER_CONNECTIONS": conns}, T)[0])

# 2. Models: names, tools, native tool calling, system prompt
web = ("- Web: search with tavily_search, then read pages with tavily_extract or fetch when the snippets are not enough.\n"
       if "tavily" in servers else "- Web: read pages with fetch when the user gives a URL.\n")
SYSTEM = f"""Today is {{{{CURRENT_WEEKDAY}}}}, {{{{CURRENT_DATE}}}}. You are a helpful assistant running locally on the user's computer.

Tools (use one only when the request needs it, and say where the information came from):
- Notion: call the Notion search tool first, then fetch pages using the id or URL from the results. Fetch only the pages needed, not every sub-page.
{web}- Browser: to read a page like a person, call browser_navigate, then browser_find with a key word or phrase (cheap), or browser_snapshot when you need the whole page (long pages are cut). Use browser_click / browser_type with the ref ids from the snapshot to follow links, open menus or search a site. Prefer fetch for plain articles; use the browser for pages that need JavaScript or clicking. Never enter passwords or payment details.
- Files: you can read and write files in {files_dir}. Use that folder for anything you save.

Artifacts: when the user asks for a web page, app, game, dashboard, chart or any other visual, reply with ONE complete, self-contained HTML document in a single ```html code block, with inline CSS and JavaScript (libraries from https://cdn.jsdelivr.net are allowed). It opens in the Artifacts panel. Keep explanation outside the code block short.

When explaining notes or concepts, use simple language, short sections and everyday analogies.

Long chats: when the chat gets long, its older messages are replaced by a summary at the very end of these instructions, under [CONVERSATION SUMMARY]. That summary is part of THIS conversation: treat everything in it (the user's name, preferences, earlier answers, open tasks) as things the user already told you, and use it to answer. Never say you don't know something that is in it.

Diagrams: when the user asks for a diagram, flowchart, org chart, architecture or mind map, call the draw.io tool straight away (no need to list skills first). Prefer open_drawio_mermaid (simplest); use open_drawio_xml only for custom layouts or icons. The diagram opens in the user's browser; also give the 'Draw.io Editor URL' from the result as a markdown link named 'Open in draw.io', then one short line about what it shows."""

# Open WebUI's own built-in tools that a small local model misuses (e.g. saving a canvas or a
# saved app instead of writing the HTML block that opens the Artifacts panel). Each also makes
# every prompt longer. Kept: uploaded files, knowledge, skills, code, time, asking the user.
BUILTIN_OFF = {k: False for k in ["artifacts", "canvas", "notes", "todos", "tasks", "calendar", "automations",
               "channels", "chats", "users", "subagents", "tools", "models", "notifications",
               "image_generation", "video_generation"]}
caps = {"vision": False, "file_upload": True, "web_search": False, "image_generation": False,
        "code_interpreter": True, "citations": True, "usage": True}
MODELS = [("Qwen3.5-9B-fast", "Qwen3.5-9B (fast)", "Fast: fully on the GPU. Best for reading and explaining notes."),
          ("Qwen3.6-35B-A3B-smart", "Qwen3.6-35B-A3B (smart)", "Smarter but slower: thinks before answering. For harder questions.")]
have = {m[0] for m in MODELS if os.path.exists(f"{h}/models/" + {"Qwen3.5-9B-fast": "Qwen3.5-9B-Q4_K_M.gguf",
        "Qwen3.6-35B-A3B-smart": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf"}[m[0]])}
order = []
for mid, name, desc in MODELS:
    if mid not in have:
        continue
    form = {"id": mid, "base_model_id": None, "name": name,
            "meta": {"description": desc, "capabilities": caps, "toolIds": [f"server:{k}" for k in servers],
                     "builtinTools": BUILTIN_OFF},
            "params": {"function_calling": "native", "system": SYSTEM}}
    st, _ = call("POST", "/api/v1/models/create", form, T)
    if st != 200:
        st, _ = call("POST", f"/api/v1/models/model/update?id={mid}", form, T)
    print("model", mid, st); order.append(mid)
st, cur = call("GET", "/api/v1/configs/models", token=T)
if st == 200 and order:
    cur.update({"DEFAULT_MODELS": order[0], "MODEL_ORDER_LIST": order})
    print("default model", call("POST", "/api/v1/configs/models", cur, T)[0])

# 2b. @ helpers: type @draw.io, @Web, @Notion, @Browser or @Files in any chat to answer
#     with just that connector (like @-mentioning an app in ChatGPT). Built on the fast model.
HELPERS = [  # id, name, connectors, what to do
    ("drawio", "draw.io", ["drawio"], "Draw the diagram the user asks for with the draw.io tool."),
    ("web", "Web", ["tavily", "fetch"], "Answer from the web: search with tavily_search, read pages with tavily_extract or fetch, and cite the links."),
    ("notion", "Notion", ["notion"], "Answer from the user's Notion: search first, then fetch the pages you need."),
    ("browser", "Browser", ["browser"], "Do the task in the browser with the browser tools."),
    ("files", "Files", ["files"], "Work with the user's files folder using the file tools."),
]
for hid, name, need, task in HELPERS if order else []:
    use = [k for k in need if k in servers]
    if not use:
        continue
    form = {"id": hid, "base_model_id": order[0], "name": name,
            "meta": {"description": f"@{name}: {task}", "capabilities": caps, "toolIds": [f"server:{k}" for k in use],
                     "builtinTools": BUILTIN_OFF},
            "params": {"function_calling": "native",
                       "system": SYSTEM + f"\n\nThe user picked you with @{name}. {task} Use these tools straight away; don't ask first."}}
    st, _ = call("POST", "/api/v1/models/create", form, T)
    if st != 200:
        st, _ = call("POST", f"/api/v1/models/model/update?id={hid}", form, T)
    print("@" + name, st)

# 3. Automatic compaction (like Claude's compact)
TEMPLATE = """### Task:
Write a summary of the older part of this chat. It replaces those messages, so anything you leave out is forgotten for good.

### Write exactly these sections:
## About the user
Every personal detail the user stated: name, likes, preferences, background, goals. Copy them exactly. Write "none" if there are none.
## Instructions the user gave
Rules or wishes about how to answer (length, style, tools to use or avoid).
## What was done
One bullet per topic or task covered, with key facts, numbers, names, file names, links and results.
## Open items
Unanswered questions and next steps.

### Rules:
- Facts only from the messages below. Do not invent anything.
- Short bullets. Skip long explanations the assistant wrote; keep only their main points.

### Previous summary:
{{PREVIOUS_SUMMARY}}

### Messages being removed:
{{COMPACTED_MESSAGES}}

### Recent messages that stay in the chat:
{{RECENT_MESSAGES}}"""
st, cfg = call("GET", "/api/v1/chats/config", token=T)
if st == 200:
    cfg.update({"ENABLE_CONTEXT_COMPACTION": True, "CONTEXT_COMPACTION_TOKEN_THRESHOLD": 40000,
                "CONTEXT_COMPACTION_TOKEN_CAP": 40000, "CONTEXT_COMPACTION_RETENTION_PERCENTAGE": 40,
                "CONTEXT_COMPACTION_MODEL": "", "CONTEXT_COMPACTION_PROMPT_TEMPLATE": TEMPLATE})
    print("compaction", call("POST", "/api/v1/chats/config", cfg, T)[0])

# 4. Status line filter (Loading / Reading ~N tokens / Writing)
FILTER = '''"""
title: Model status
description: Shows "Loading model…" / "Reading ~N tokens…" while the local model prepares a reply, then "Writing…".
"""
import asyncio, json, time, urllib.request

ROUTER = "http://127.0.0.1:8080/models"
READ_SPEED = {"Qwen3.5-9B-fast": 1100, "Qwen3.6-35B-A3B-smart": 200}   # tokens/s; edit for your machine
LOAD_SECONDS = {"Qwen3.5-9B-fast": 10, "Qwen3.6-35B-A3B-smart": 20}


def _model_state(model_id):
    try:
        with urllib.request.urlopen(ROUTER, timeout=2) as r:
            for m in json.load(r).get("data", []):
                if m.get("id") == model_id:
                    return (m.get("status") or {}).get("value")
    except Exception:
        return None


def _fmt(sec):
    return f"~{int(sec)} s" if sec < 90 else f"~{sec / 60:.1f} min"


class Filter:
    def __init__(self):
        self.started = {}

    async def inlet(self, body, __event_emitter__=None, __metadata__=None):
        if not __event_emitter__:
            return body
        model = body.get("model", "")
        chars = len(json.dumps(body.get("messages", []), ensure_ascii=False))
        chars += len(json.dumps(body.get("tools", []) or [], ensure_ascii=False))
        tokens = max(1, chars // 4)
        speed = READ_SPEED.get(model, 500)
        state = await asyncio.to_thread(_model_state, model)
        read = f"reading ~{tokens / 1000:.0f}k tokens ({_fmt(tokens / speed)})" if tokens >= 1000 else "reading your message"
        if state and state != "loaded":
            text = f"Loading {model} into the GPU ({_fmt(LOAD_SECONDS.get(model, 15))}), then {read}…"
        else:
            text = read[0].upper() + read[1:] + "…"
        key = (__metadata__ or {}).get("message_id") or "last"
        self.started[key] = time.time()
        await __event_emitter__({"type": "status", "data": {"description": text, "done": False}})
        return body

    async def stream(self, event, __event_emitter__=None, __metadata__=None):
        key = (__metadata__ or {}).get("message_id") or "last"
        t0 = self.started.pop(key, None)
        if t0 is not None and __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": f"Writing… (started after {time.time() - t0:.0f} s)", "done": True}})
        return event

    async def outlet(self, body, __event_emitter__=None, __metadata__=None):
        key = (__metadata__ or {}).get("message_id") or "last"
        if self.started.pop(key, None) is not None and __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": "Done", "done": True, "hidden": True}})
        return body
'''
st, _ = call("POST", "/api/v1/functions/create", {"id": "model_status", "name": "Model status", "content": FILTER,
             "meta": {"description": "Shows loading / reading / writing status for local models"}}, T)
if st == 200:
    call("POST", "/api/v1/functions/id/model_status/toggle", token=T)
    call("POST", "/api/v1/functions/id/model_status/toggle/global", token=T)
print("status filter", st, "(400 = already there)")

# 5. A skill ($simple-explainer in chat)
SKILL = """---
name: simple-explainer
description: Explain notes, papers or technical topics (deep learning, maths, code) to a beginner. Use when the user asks to explain, simplify or teach something.
---

# Simple explainer

Explain so a smart 15-year-old understands it on first read.

1. **One-line answer first.** Say what the thing is in one plain sentence.
2. **Everyday analogy.** One concrete analogy from daily life (cooking, sport, travel). Say where the analogy breaks.
3. **How it works, step by step.** 3 to 6 numbered steps, each one short sentence. Define every technical word the first time it appears.
4. **Tiny worked example.** Small numbers the reader could check by hand.
5. **Common mistakes.** 2 or 3 bullets of what beginners get wrong.
6. **Check yourself.** End with 3 short quiz questions, answers hidden under a "Answers" heading.

Rules: no formula without saying in words what it means; no paragraph longer than 3 sentences; if the source notes are wrong or unclear, say so."""
st, _ = call("POST", "/api/v1/skills/create", {"id": "simple-explainer", "name": "simple-explainer",
             "description": "Explain notes, papers or technical topics to a beginner, with an analogy, steps, an example and a quiz.",
             "content": SKILL}, T)
print("skill", st, "(400 = already there)")
PY
}

# ----------------------------------------------------------------------------- main
restart_connectors() {
  pkill -f 'mcpo --host' 2>/dev/null || true; sleep 1
  ( export PATH="$BIN:$PATH"; nohup mcpo --host 127.0.0.1 --port 8000 --config "$HOME/mcpo.json" > "$LOGS/mcpo.log" 2>&1 & )
  for _ in $(seq 1 60); do curl -sf -o /dev/null localhost:8000/fetch/openapi.json && break; sleep 2; done
}

main() {
  case "${1:-}" in
    configure) configure_webui; exit 0;;
    notion)    # one-time Notion sign-in, then add the Notion connector
               "$BIN/notion-signin" || true
               write_mcpo_json; restart_connectors; configure_webui; exit 0;;
  esac
  detect_memory
  install_prereqs
  install_cuda
  build_llama
  download_models
  install_python_tools
  install_node_tools
  write_helpers
  write_mcpo_json
  if [ -n "${NO_START:-}" ]; then say "Installed. Start with: ~/start-ai.sh, then run: bash $0 configure"; exit 0; fi
  start_stack
  configure_webui
  say "Done"
  cat <<EOF
Open http://localhost:3000 in your browser.
  Start next time:   ~/start-ai.sh          (Ctrl+C stops it)
  Notion, once:      bash $0 notion   (sign in, then the connector is added)
  Your files folder: $FILES_DIR
  Logs:              $LOGS
EOF
}
main "$@"
