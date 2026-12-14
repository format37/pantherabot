# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Pantherabot is a conversational Telegram bot named "Janet" powered by Claude (via `claude_agent_sdk`) with tool access. It's a FastAPI-based server that integrates with Telegram via a separate telegram bot server, providing conversational AI capabilities with tool calling, image generation/understanding, web search, and file handling.

The bot is part of a three-component architecture:
- Telebot server (separate repo: github.com/format37/telegram_bot), the relay that forwards updates here
- Panthera bot (this repo)
- LLM service: Claude subscription via `claude_agent_sdk` (flat-rate, not per-token)

## Development Commands

```bash
# Full rebuild and deploy (sources .env, rebuilds both containers)
./compose.sh

# View logs
./logs.sh  # runs: docker compose logs -f -t

# Health check
curl http://localhost:4221/test

# Tests (no Docker, no Telegram, no Claude): a venv with server/requirements.txt and pytest
python -m pytest tests -q
```

The server runs on port 4221 via `network_mode: host`. Environment variables go in `.env` (copy from `.env.example`).

**Prerequisites:** the bot has its own Claude config dir, `~/.claude-bot` on the host (mounted at `/home/appuser/.claude-bot`), and authenticates with `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token` in `.env`. See README.md.

## Architecture

Two containers: `panthera_gptaidbot` (the head: FastAPI, the Claude CLI, every secret) and `panthera_sandbox` (the hands: runs the model's code, no network, no secrets), connected by a Unix socket in `./run`.

### Source Files

**server.py** — FastAPI endpoints and Telegram delivery:
- `POST /message`: validates access, saves the message to the history, and when addressed starts the answer in the background (`answer_in_background()`), so the relay's thread is free again at once
- `POST /edited_message`: rewrites an edited message's history record in place; never answers
- `POST /inline`: inline query handler (photo/group selection)
- `GET /test`: health check
- `human_record()` / `attached_files()`: the one builder for human history records (messages, albums, edits)
- `call_llm_response()`: runs an answer through `edits.answer()`, then saves it and sends its outbox and text (`deliver()`, in a worker thread)
- `flush_media_group()`: buffers Telegram albums (media groups) for `MEDIA_GROUP_WAIT_SECONDS` before saving and answering

**panthera.py** — history, prompts and the model call:
- `save_record()` / `rewrite_record()` / `find_human_records()` / `read_chat_history()`: chat history on disk
- `prepare_prompt()`: reads the history (synchronously) and returns the prompts and the context
- `generate()`: calls `_claude_agent_query()`, strips tool-name artifacts, retries an empty answer; saves nothing
- `_claude_agent_query()`: `claude_agent_sdk.query()` with no built-in tools and the in-process MCP server

**edits.py** — the edit rule: attempts, cancellation, the pre-send check, the regeneration cap, and the limit of `MAX_CONCURRENT_ANSWERS` answers at once. Files that arrive apart from their text restart an answer by the same means (`record_attachment()`).

**bot_tools.py** — the model's tools, as an in-process MCP server built per attempt (`create_bot_server()` / `build_tools()`), with chat_id and message_id in closures: `run_command` (sandbox), `view_image`, `send_file`, `generate_image`, `wolfram_alpha`, `web_search` / `deep_research` (Perplexity), `render_math`, `remember` / `forget` / `replace_memory`, `update_system_prompt` / `reset_system_prompt`, `set_model` / `set_effort`, and `send_to_kindle` for the senders who may send books (`kindle_enabled`).

**tools_cli.py** — implementations behind several tools (Gemini images: `make_image()` builds the request per `output`, reads the response and packs the files; Wolfram|Alpha, formula PNGs, prompt files, per-chat model and effort) and an operator CLI: `python3 tools_cli.py <tool> '<json_args>'`.

**research.py** — Perplexity through its Agent API (`/v1/agent`; Sonar chat completions ended 2026-09-27): `search()` (Pro Search, preset `low`, synchronous, run in a thread) and `start()`, which runs a deep research job (preset `medium`/`high` by effort, an API background run polled every `POLL_SECONDS`) as a task of the event loop, independent of the answer that started it. When the job ends it calls `server.research_done()`: the report goes to the chat as a `.md` document, its text is filed as a history record from `deep_research (tool)` (suffix `research-{message_id}`, so an edit never touches it), and an answer to it starts as for any message. One job per message, `MAX_RESEARCH_JOBS` per process. Needs `PERPLEXITY_API_KEY`; without it both tools return an error. No Perplexity MCP server is attached.

**kindle.py** — books for the Kindle, through the Kindle server (github.com/format37/mcp-kindle; on the production VPS it is `https://mcp.latentstate.dev/kindle/`, the server of the claude.ai connector). That server speaks MCP only, so the module is a small MCP client of its own (JSON-RPC in HTTP POSTs with httpx, a session per job); no MCP server is attached to the model. `build()` runs inside the `send_to_kindle` tool: `create_book`, `set_document`, `generate_images` (the cover), `preview_book`, so a build error, the lint report and the first `PREVIEW_PAGES` reach the model. `send()` (`send_book`) runs when the answer is sent. `INSTRUCTIONS` is the system prompt's Kindle section. Needs `KINDLE_MCP_URL` (and `KINDLE_MCP_TOKEN`, one of the server's `MCP_TOKENS`). The server has one Kindle, so who may send to it is a list: `kindle.allowed(user_id)` is true for the Telegram user ids in `data/kindle_users.txt` (one per line, read on every message, not in git), or for the admins when there is no such file. It goes by the sender, in any chat: `server.may_send_books(message)` becomes `kindle_enabled`, which travels beside `tools_enabled` to `get_system_prompt()` (the Kindle section) and `build_tools()` (the tool). The first rule, the admin's private chat only, failed the same day (2026-12-14): the admin asked for a book in a group, Janet had no such tool there, made a PDF and said she could not reach the Kindle. The answer that presents a deep research has no sender: there `kindle_enabled` is `kindle.allowed(chat_id)`, true in a listed user's private chat.

**memory.py** — per-chat long-term notes in `data/users/{chat_id}/CLAUDE.md`, injected into the system prompt and kept across `/reset`.

**exec_service.py** — the sandbox's exec service (`panthera_sandbox`), reached over `./run/exec.sock`. A command is killed when it times out or when the head hangs up (its answer was cancelled).

### Primary Model Configuration

Configured in `config.json`:
```json
{
    "TOKEN": "TELEGRAM-BOT-TOKEN",
    "primary_model": "claude-fable-5-1",
    "token_limit": 50000
}
```

The `primary_model` is the default model, passed to `claude_agent_sdk` as the model parameter. The `token_limit` controls chat history pruning.

Model and effort are per chat: `data/model/{chat_id}.txt` (`tools_cli.get_model()`, one of `tools_cli.MODELS`: claude-opus-5-5, claude-fable-5-2, claude-fable-5-1, claude-sonnet-5-5, claude-haiku-5-5; default `primary_model`) and `data/effort/{chat_id}.txt` (`tools_cli.get_effort()`: `low`, `medium`, `high`, `xhigh`, `max`; default `high`). Every model runs every effort. The model sets them with the `set_model` / `set_effort` tools when a user asks, from the next answer on (the running answer keeps its own). They survive `/reset`, which replies with the bot's name, the model and the effort. The system prompt states the model and the effort. Fable 5.2 needs the CLI of sdk 0.2.184 (2.1.327; the model asks for 2.1.290 or newer, and sdk 0.2.159 answered it with an API error 400): a model newer than the bundled CLI means raising the `claude-agent-sdk` pin.

### How Tools Work

`_claude_agent_query()` passes `tools=[]`: the model has no Bash, Read or Write. Everything it can do is an MCP tool: the `bot` server from `bot_tools.py` (`mcp__bot__*`), search included (`web_search` / `deep_research`). `strict_mcp_config=True` and `setting_sources=[]` keep out anything written into the config dir. Code runs in the sandbox through `run_command`. Senders not in `data/users.txt` (guests in a granted group) get no tools at all. Tool usage is described in `TOOL_INSTRUCTIONS` in `panthera.py`, appended to the system prompt for authorized senders only.

Tools never send to the chat themselves. `send_file`, `generate_image` and `render_math` append a `bot_tools.Outgoing` (the bytes, taken when the tool runs) to the attempt's outbox, up to `MAX_OUTBOX_BYTES`. The outbox is sent just before the answer's text, and only for the attempt that is sent.

A book for the Kindle waits in the outbox the same way, as a `kindle.Book` (the book stays on the Kindle server; the item holds its id). `server.send_books()` e-mails it first of all when the answer is committed, before the answer is saved: if the server refuses or does not answer, a line that says so is appended to the answer, in the chat and in the history. A second `send_to_kindle` call with the same title in one attempt replaces the book (same workspace, same cover unless its prompt changed); a call that fails drops the earlier build too, since its document is already replaced.

### Adding a New Tool

1. Define it with `@tool` inside `bot_tools.build_tools()` and add it to the list at the end of that function.
2. Add its name to `bot_tools.TOOL_NAMES` (it becomes `mcp__bot__<name>` in `allowed_tools`).
3. A tool that delivers a file appends an `Outgoing` to `outbox` rather than sending it.
4. Document it in `TOOL_INSTRUCTIONS` in `panthera.py`.

### Chat History

Stored per chat in `data/users/{chat_id}/chats/{chat_id}/`, one JSON file per record, named `{save-time}_{message_id}.json` (save-time is the container's local time, Pacific, down to microseconds). An answer is filed under the id of the message it answers.
```json
{"type": "HumanMessage", "text": "user_name: ...\nmessage_text: ...", "images": [],
 "message_id": 123, "raw_text": "...", "file_unique_ids": []}
```
- `text` is what the model sees; `raw_text` is the text or caption as sent. `text` starts with the sender: `user_name:` (the Telegram login) and `full_name:` (first and last name), with `(no username)` / `(no name)` when Telegram has none (`panthera.get_sender()`); records older than 2026-10-22 have only `user_name:`, the login in groups and the first name in private chats. An edited record also has `edit_date` (UTC), shown as an `edit_date:` line in `text`. An album record adds `media_group_id` and `captions` (per item) and is filed under its first item. Records older than 2026-09-16 have only `type`, `text` and `images`; their id comes from the file name.
- **Order is file mtime.** A record is written once (`save_record()`), and only `rewrite_record()` changes it afterwards, keeping its mtime. Never sort by ctime: a `chown -R` or any rewrite changes it.
- `read_chat_history()` loads the newest records that fit the token limit and 2040 messages, deletes the rest, and returns the human records it loaded (the context).

### Message Flow

1. The relay forwards a message to `/message`.
2. `user_access()` validates authorization (checks `data/users.txt`, group membership).
3. Commands (`/add`, `/remove`, `/help`, `/reset`, `/memory`, `/forget`, `/start`, `response:`) are handled and not saved.
4. The human record is built (`human_record()`) and saved.
5. Janet answers if: private chat, `/*` or `/.` prefix in a group (on any caption of an album), or a reply to the bot. The request returns now; the answer runs as a background task.
6. `edits.answer()` runs attempts. Each attempt reads the history (`prepare_prompt()`, current message from its record) and generates (`generate()`), with files going to its outbox.
7. Before sending, the pre-send check discards an attempt whose context was edited meanwhile, and a new attempt starts.
8. The answer is saved as an `AIMessage`, and its outbox and text are sent as a Telegram rich message (fallbacks: a `.txt` document, then MarkdownV2).

**Edits** (the relay forwards them only with `"forward_edits": 1` in its `bots.json`):
1. `/edited_message` finds the message's human record by its file-name suffix and rewrites it in place with `edit_date`. An edit that changes neither the text/caption nor the files is ignored.
2. An edit never answers and never runs a command. A sent answer is final.
3. If an answer is being generated from a context that includes the message, the running attempt is cancelled (its CLI ends about 5 s later, its sandbox command at once). The answer is regenerated once edits stop for `DEBOUNCE_SECONDS` (waiting `MAX_SETTLE_SECONDS` at most), at most `MAX_REGENERATIONS` times; after that the next attempt is sent as is.
4. An album is found by the edited item's id or, for the other items, among the nine ids before it (the album is filed under its first item). An album still being collected just gets the new caption; a caption change that leaves the album's text the same only updates the record's `captions`.

**Files sent apart from their text.** Telegram can deliver one send as two messages: the text, then its photos as a message, or an album, with no caption (seen with a 985-character text, which the client did not make the caption). The answer starts when the text arrives, before the photos are saved (an album waits `MEDIA_GROUP_WAIT_SECONDS`), and on 2026-12-13 it said that no photo was attached. So a message with files and no text, from the sender of a message that is being answered and dated within `edits.ATTACHMENT_SECONDS` of it, restarts that answer as an edit does (`edits.record_attachment()`, called right after the record is saved) and starts no answer of its own. The logs then show `files of the request arrived as message N: cancelling ...`. Once the answer is sent, or past the regeneration cap, such a message is handled as before: saved, and answered only if it would be anyway (an album in a private chat).

### Message Formatting

Answers go out as Telegram rich messages (`sendRichMessage`, standard Markdown, up to 32768 chars). The MarkdownV2 fallback uses placeholder tokens to avoid conflicts with Telegram's escaping:
- `&&&` → `*` (bold), `%%%` → `_` (italic), `@@@` → `__` (underline)
- `~~~` → `~` (strikethrough), `||` → `||` (spoiler), ` ``` ` → ` ``` ` (code blocks)

These are replaced with UUIDs before `escape_markdown()`, then restored after.

### File Path Handling

Image paths from Telegram include user prefixes like `/6014837471:AAE5.../file.jpg`. Always clean with:
```python
re.sub(r'^/[^/]+:', '/', file_path)
```
This is done in `server.attached_files()`. Tools accept only paths under the Telegram file store or the chat's sandbox work dir (`bot_tools._resolve()`).

### User Access Control

- `data/users.txt`: Authorized user IDs
- `data/admins.txt`: Admin user IDs (for `/add`, `/remove` commands)
- `data/granted_groups/{chat_id}.txt` / `data/denied_groups/{chat_id}.txt`: Cached group access decisions
- Group access: checks if any authorized user is a member of the group

### Telegram API

Uses a local Telegram bot server, not the official API:
```python
telebot.apihelper.API_URL = 'http://localhost:8081/bot{0}/{1}'
telebot.apihelper.FILE_URL = 'http://localhost:8081'
```

### Response Size Handling

An answer that cannot go out as a rich message and is over 4096 chars is sent as a `.txt` document with a heuristic file name (`generate_filename()`).

### System Prompts

Default prompt defined in `Panthera.get_system_prompt()`. Per-chat custom prompts stored in `data/custom_prompts/{chat_id}.txt`. `FORMATTING_INSTRUCTIONS` and the chat's memory are always appended; `TOOL_INSTRUCTIONS` only for authorized senders.

## Key Conventions

- Group chat IDs are negative, user IDs are positive. `chat_id` and `user_id` are used interchangeably for private chats.
- Image file_ids are stored as empty files in `data/users/{chat_id}/images/` for inline query caching (written when a generated image is sent).
- The model is `tools_cli.get_model(chat_id)`: the chat's choice, else `primary_model` in `config.json`. Never rely on the user session `model` field.
- The `data/` directory is volume-mounted from the host; `config.json` is separately mounted.
- `server/panthera.py` and `server/server.py` use CRLF line endings; keep them.
- A new module in `server/` needs its own `COPY` line in `server/Dockerfile`.
- Nothing that takes seconds may run on the event loop (the Gemini call once froze every chat for 40 s): use `asyncio.to_thread`.
- The CLI passes a tool result on as one line of JSON, with an image in it twice as base64, and the SDK ends the answer (`CLIJSONDecodeError`, "exceeded maximum buffer size") when a line is over its buffer: 1 MB by default, which a 930 KB photo overran on 2026-10-06. Hence `view_image` hands the model at most 2000 px a side (the CLI scales down to that anyway), 3.75 megapixels and `VIEW_MAX_BYTES` (360 KB), re-encoding a larger file as JPEG (`bot_tools.image_for_model()`), and `panthera.SDK_MAX_BUFFER_BYTES` raises the buffer to 16 MB. A tool that returns something large must stay under that.
- `generate_image` reaches Gemini through **Vertex AI** when `VERTEX_SA_JSON_B64` is set (the production VPS: the Gemini Developer API refuses that host's address for every project, and no billing change fixes it), and through `GEMINI_API_KEY` otherwise. On Vertex the model is Nano Banana 3, `gemini-nano-banana-3` (location `global` only; $0.05 per 2K image); on the Developer API, which does not offer it, Nano Banana Pro, `gemini-3-pro-image`. `GEMINI_IMAGE_MODEL` in `.env` overrides the default on either door: `gemini-3-pro-image` is the rollback, and it makes plain images only.
- `generate_image` always asks for 2K (a Telegram HQ photo; no 4K, 8K or upscaling), an aspect ratio only when the model passes one (`tools_cli.ASPECT_RATIOS`), and at most 14 input images, never an SVG. Its `output` is `image` (photos), `transparent` (PNG documents), `layers` (one input image split into PNG documents, back to front: about a minute, 4..7 images' cost) or `svg` (`task=SVG_LAYERING`, 300 s timeout: the preview as a photo, then `image.svg` as a document; the SVG part can be missing). Every image of a response is kept; a `finish_reason` other than STOP is an error. Measured 2026-12-10: an image 15 s and 4.3 MB; layers 66 s, PNGs of 4..12 MB (hence `view_image` reads up to 20 MB); an SVG 64 s, 11 MB, with its raster layers inlined and its fonts named through a Google Fonts `@import`, not embedded. Nothing is stored for follow-ups: a reply to a file the bot sent brings it back in `file_list`.
- `send_to_kindle` escapes `<` and `>` inside the diagram and formula elements itself (`kindle.escape_sources()`): the Kindle server parses the document as HTML before it renders them, and on 2026-12-14 raw `<br/>` tags in Mermaid labels were lost and ran the words together. The model sees the first ten pages of the build (25..100 KB each; four did not reach the diagram of a 13-page book). Measured that day against the local server with the real CLI: a 9 KB document built in about 5 s, ten pages were 1.1 MB of base64 and passed the CLI. A picture from the chat goes into a book as a `data:` URI in the HTML (a 430 KB JPEG survived, measured the same day): the model prepares it in the sandbox and passes `path`; `MAX_HTML_CHARS` leaves room for that. The server takes no uploaded files.
- An SVG is converted to PNG **in the sandbox** (an uploaded one is untrusted input) with `resvg_py` and the DejaVu fonts from the Dockerfile's apt step (Latin, Cyrillic, Georgian). resvg maps no generic family to DejaVu by itself: the call must pass `font_family`, `serif_family`, `sans_serif_family` and `monospace_family`, or no text is drawn. The call is spelled out in `TOOL_INSTRUCTIONS`.
- Colons in Telegram file paths require bind mounts on Linux (see README.md for `mount --bind` instructions).
