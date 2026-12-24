# Local AI in one file

One script that sets up a private, local ChatGPT/Claude-style assistant on **Ubuntu 22.04/24.04** (NVIDIA GPU, also inside WSL2) or **macOS on Apple Silicon**. Everything runs on your computer; the chat app is only reachable from it.

## What you get

| Part | What it is |
| --- | --- |
| Models | Qwen3.5-9B (fast) and, if the machine has enough memory, Qwen3.6-35B-A3B (smart), served by llama.cpp (CUDA or Metal) with 64k context |
| Chat app | Open WebUI at http://localhost:3000, no login, model picker |
| Connectors | Web page reading, Tavily web search, Notion (read-only), files in one folder, a visible browser (Playwright), draw.io diagrams |
| @ mentions | Type `@draw.io`, `@Web`, `@Notion`, `@Browser` or `@Files` in any chat to answer with just that connector |
| Extras | Automatic compaction of long chats, a "Loading / Reading / Writing" status line, artifacts, code running, a `simple-explainer` skill |

## Install

```bash
git clone https://github.com/sucheendra93-oss/local_claude_setup.git
cd local_claude_setup
bash local-ai-setup.sh
```

It asks for your `sudo` password (packages, CUDA toolkit) and, optionally, a free Tavily key for web search (tavily.com). Downloads are large (the big model is ~13.7 GB), so the first run takes a while. Re-running is safe: finished steps are skipped.

Options (set before the command, e.g. `WITH_35B=0 bash local-ai-setup.sh`):

| Variable | Meaning |
| --- | --- |
| `TAVILY_API_KEY` | Web search key; asked for if not set |
| `WITH_35B` | `1` / `0` to force the big model on or off (default: decided by memory) |
| `FILES_DIR` | The one folder the AI may read and write (default `~/LocalAI/files`) |
| `LLAMA_REF` | llama.cpp commit to build (default: the tested one) |
| `NO_START` | `1` = install only, don't start |

## After install

| Command | What it does |
| --- | --- |
| `~/start-ai.sh` | Start everything, then open http://localhost:3000 (Ctrl+C stops it) |
| `bash local-ai-setup.sh notion` | One-time Notion sign-in, then adds the Notion connector |
| `bash local-ai-setup.sh configure` | Re-apply the chat app settings (while it is running) |

Logs are in `~/.cache/ai-logs`.

## What is not in this repo

Your keys (`~/.search-key`), Notion sign-in (`~/.mcp-auth`), chats (`~/.open-webui`) and models stay on your machine. The script creates or downloads them.

## Status

Tested in parts on Windows 11 + WSL2 Ubuntu 24.04 with an RTX 2080 Super (8 GB). Not yet run end to end on a fresh Ubuntu machine or a Mac.
