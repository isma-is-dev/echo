# Voice Orchestrator (Echo local fork)

Echo's always-on Live loop can now act as a voice-first orchestrator:
instant desktop actions stay in the local fast loop, while repository/code
work is delegated to a background OpenCode subagent with screen context and
its own branch/worktree.

## What it does

| You say (examples) | Route | What happens |
| --- | --- | --- |
| "Abre https://example.com", "hazme una captura", "haz clic en Guardar" | `INSTANT` | Echo's existing fast local loop. No subagent, no waiting for a planner. |
| "¿Qué pone aquí?", "¿qué hora es?", "explícame este error" | `ANSWER` | Quick answer from Echo; spoken only in call mode/TTS. |
| "Hazme cambios en este repo...", "crea una rama/PR", "arregla el bug", "despliega con Dokploy", "automatiza esto" | `SUBAGENT` | Echo confirms and launches a background OpenCode job in a new branch/worktree, with a screenshot and window/repo context. You can keep talking. |
| "Transcribe esta conversación" ... "deja de transcribir" | `TRANSCRIPTION` | Echo records the live transcript locally and, on stop, launches a background OpenCode analysis (summary, decisions, action items, risks). |
| "Modo pasivo" / "modo activo" | mode change | Passive (default in config) ignores ambient chatter that is not addressed to Echo; active is the classic behaviour. |
| "Modo llamada" / "modo texto" | voice mode | Call mode enables spoken Castilian replies; text mode disables audio and keeps on-screen text only. |
| "¿Cómo va la tarea?", "para el subagente" | `CONTROL` | Queries (including latest progress) or interrupts background code jobs. |
| "sí" / "no" after a risky request | confirmation | Deploy, push, merge, delete and similar tasks wait for an explicit next-turn yes before launching OpenCode. |

Ambient chatter in passive mode is ignored unless it starts with the assistant
name ("Echo, ...", "oye Echo, ...") or is a short command/question.

## Modules

- `src/freefall/orchestrator/types.py` — shared enums and `RouteDecision`.
- `router.py` — deterministic Spanish/English intent routing, modes and
  reasoning tiers. No network needed for instant decisions.
- `model_policy.py` — single DeepSeek V4.1 Flash 1214 policy with
  `low` / `high` / `max` reasoning and free-only fallbacks. Paid models
  (Anthropic, OpenAI, OpenCode Go, etc.) are rejected.
- `repo_registry.py` — project registry, repo detection and branch/worktree
  naming.
- `opencode_bridge.py` — async client for the local OpenCode V2 service:
  discovers `service.json`, creates a git worktree/branch, creates the
  session, sends the prompt + screenshots/docs, waits for completion,
  interrupts, and extracts preview/PR URLs.
- `transcript.py` — real-time conversation transcript, JSONL persistence and
  analysis prompt builder.
- `service.py` — façade shared by `LiveAgent.tool_code` and tests.
- `src/freefall/audio/spanish_tts.py` and `local-ai/stt_server.py` — optional
  local Castilian voice for call mode.
- `src/freefall/live/local.py` — intercepts background/transcription/ambient
  routes before the GUI planner; existing instant commands keep their old
  path.
- `src/freefall/live/agent.py` — registers the `code` tool, runs background
  OpenCode jobs (they survive takeover/steering), announces completion and
  supports status/stop.

## Model policy

All remote reasoning must stay on DeepSeek V4.1 Flash 1214:

- canonical model: `deepseek-v4.1-flash-1214`
- accepted aliases: `deepseek-v4.1-flash-1214`,
  `deepseek-v4.1-flash-free`, `opencode/deepseek-v4.1-flash-free`,
  `deepseek/deepseek-v4.1-flash-free`, `deepseek-v4.1-flash`
- reasoning tiers: `low` (instant/simple), `high` (moderate tasks),
  `max` (complex/architectural/multi-file tasks)
- fallbacks: free DeepSeek Flash variants only; paid/other models raise
  `ModelPolicyError`.

Recommended local `~/.config/freefall/config.toml` (the existing free
OpenCode proxy in this machine already points to
`deepseek-v4.1-flash-free` via `http://127.0.0.1:8798/v1`):

```toml
provider = "openai-compatible:deepseek-v4.1-flash-free"
reasoning_effort = "low"
live_provider = "local:owl"
orchestrator_enabled = true
orchestrator_mode = "passive" # ambient-aware default; "active" is classic always-command
orchestrator_opencode_provider = "opencode"
orchestrator_opencode_model = "deepseek-v4.1-flash-free"

[base_urls]
openai-compatible = "http://127.0.0.1:8798/v1"
```

Local vision/grounding, STT and TTS models are on-device and are not remote
model calls.

### Fast local reply model research (EcoRouter / EcoGPT Instant)

Karsten Palmer's December 2026 video/paper ("EcoRouter: Sub-30ms Unified
Pre-Turn Routing, Adaptive Reasoning Effort, and Zero-LLM Generative Instant
Replies on Partitioned Blackwell GPUs") is a hosted/product research system:
the public repository contains the paper, metrics and figure scripts, not
model weights, and its low-latency serving numbers depend on Blackwell B300 /
MIG GPUs. It is not a drop-in local model for this Windows machine today.

The orchestrator keeps the same two-speed idea without a second LLM:
deterministic routing answers instantly locally, and only non-trivial work
goes to DeepSeek V4.1 Flash 1214 (low/high/max). A small local classifier can
be plugged in later behind `IntentRouter` if a suitable open-weights model
becomes available.

## Repository registry

Create `~/.config/freefall/repos.json` (or set `ECHO_REPOS_FILE` /
`orchestrator_repos_file`) with your projects:

```json
{
  "repos": [
    {
      "name": "Atlas",
      "path": "C:/Users/atton/Desktop/Code/01-dominios/Zemios/04-servicios/Atlas",
      "aliases": ["la web de Zemios", "atlas"],
      "base_branch": "develop",
      "test_command": "npm test",
      "build_command": "npm run build",
      "preview_command": "npm run dev",
      "deploy_command": "",
      "preview_url": ""
    }
  ]
}
```

A repo is resolved from (in order): explicit repo name in the sentence or
`context.repo`, the active window/path/cwd if it is inside a git repo, the
registry aliases, or the foreground window/url/title (including
`front_title`/`front_url` from Live state and a `preview_url` host/port match
such as `http://localhost:4321`). If it is still ambiguous the voice command
asks which repo to use instead of guessing. For conversation analysis without
a repo mention, a single registered repo is used.

## OpenCode requirements

- OpenCode must be reachable locally: Echo reads
  `~/.local/state/opencode/service.json` (override with
  `OPENCODE_SERVICE_JSON`). If OpenCode is not running, starting a code job
  fails cleanly with a spoken/text note.
- OpenCode's workspace config supplies GitHub/Cloudflare/Dokploy MCP tools and
  its own subagents. Echo passes the session location (the new worktree) and
  the model variant (`low`/`high`/`max`).
- **OpenCode dev compatibility:** before creating a session the bridge reads
  `GET /api/info` (version/capabilities) and `GET /api/model`. If the
  configured free model or a reasoning variant was renamed/removed by a dev
  build, it resolves the nearest supported variant or falls back only to a
  free `opencode` model (never `opencode-go` or a paid model). Wait/message
  endpoints fall back between `/api/experimental/session/{id}/wait` and
  `/api/session/{id}/wait` (and `/message`/`/messages`). Session message
  parsing understands current dev-1640 shapes (assistant `content` text parts
  + reasoning parts + `synthetic` prompts) and older V2 shapes.
- Smoke-tested live against OpenCode dev `0.0.0-dev-1640` (model resolution,
  worktree/session creation, prompt, completion, file change and session
  cleanup).
- Each job creates `echo/<slug>` and a worktree under
  `<repo parent>/.echo-worktrees/<repo>/<slug>` (override with
  `orchestrator_worktree_root` / `ECHO_WORKTREE_ROOT`).
- Screenshots are saved under a sibling `.echo-context/<task>/<image>` folder
  and passed to OpenCode as files; the prompt also includes window title,
  URL/path context and project test/build/deploy commands.
- The prompt asks OpenCode to stay in the worktree, run checks, commit, and
  return preview/PR links if requested. Push/deploy still depend on your
  project and OpenCode permission rules.

## Ambient transcription

- "transcribe esta conversación" / "transcribe this conversation" starts a
  local transcript. Utterances are recorded silently instead of being
  executed. "deja de transcribir" closes it and launches a background
  OpenCode analysis with summary, decisions, action items, open questions and
  risks.
- Transcripts are kept in memory and can be persisted as JSONL with
  `TranscriptionController.save_jsonl(path)`.

## Castilian call-mode voice (optional)

Echo already speaks English through Kokoro-82M ONNX CPU and falls back to
Piper for Spanish. The orchestrator adds optional Spanish Kokoro support:

- voices: `ef_dora`, `em_alex`, `em_santa` (Apache-2.0 Kokoro-82M,
  `voices-v1.0-es.bin`)
- if the Spanish Kokoro voices/G2P are not installed, it falls back to Piper
  `es_ES-davefx-medium.onnx`
- text on the floating notes remains available even when voice is off.

Environment overrides (read by `local-ai/stt_server.py`):

```
ECHO_CALL_MODE=1
ECHO_TTS_ES_ENGINE=kokoro     # or piper
ECHO_KOKORO_ES_VOICE=ef_dora  # ef_dora | em_alex | em_santa
ECHO_KOKORO_ES_SPEED=1.0
ECHO_TTS_ES_PIPER=es_ES-davefx-medium.onnx
```

Place Kokoro files under `local-ai/voices/kokoro/`:
`kokoro-v1.0.onnx`, `voices-v1.0.bin`, `voices-v1.0-es.bin`.
No model is downloaded at runtime.

## Testing

```powershell
cd 99-temporal/_worktrees-aparcados/echo-voice-orchestrator
$env:PYTHONPATH = "$PWD\src"
& "C:\Users\atton\Desktop\Code\01-dominios\Personal\02-interno\echo\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_orchestrator_model_policy.py `
  tests/test_orchestrator_router.py `
  tests/test_orchestrator_repo_registry.py `
  tests/test_opencode_bridge.py `
  tests/test_orchestrator_transcript.py `
  tests/test_spanish_tts.py `
  tests/test_orchestrator_service.py `
  tests/test_orchestrator_integration.py `
  tests/test_orchestrator_compat.py
```

The upstream snapshot in this fork omits `scripts/`, `protocol/` and
`.github/`, so a few pre-existing packaging/CI tests cannot collect in a
worktree; those are unrelated to the orchestrator tests above.

## Privacy and safety

- Voice routing uses deterministic rules; no extra cloud model is called for
  routing.
- Ambient chatter is not acted on in passive mode; transcript mode is
  explicit and only starts when asked.
- Background jobs live in a separate branch/worktree; your working tree is
  not touched.
- Destructive actions (deploy/push) can set `needs_confirmation` for the
  integration layer; OpenCode permissions remain the final gate.
