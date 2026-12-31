# panthera bot
Conversational telegram bot docker server  
![Structure](assets/structure_v1.png)  
* [Telebot server](https://github.com/format37/telegram_bot)  
* [Panthera bot](https://github.com/format37/pantherabot)  
* [OpenAI API](https://developers.openai.com/api/docs) (GPT-6.3 Astra by default)
# head and hands
Two containers. `panthera_gptaidbot` (the head) runs FastAPI, calls the
model, and holds every secret — the Telegram token, the API keys and `data/`. It
gives the model **no built-in tools at all**: no shell, no file access. Everything
the model can do is a function defined in `server/bot_tools.py` and run here.

`panthera_sandbox` (the hands) runs whatever code the model writes, and holds
nothing: no secrets, no `data/`, and `network_mode: none` — it
has no network stack, so there is nowhere to send anything and nothing on the
host it can dial. The head reaches it over a Unix socket in `./run`, which is why
it needs no network. Per-chat scratch space lives in `./work/{chat_id}`; the head
mounts it read-only to view or deliver the files produced there.

Both directories are tracked with a `.gitkeep` so the checkout owns them. If they
are missing when compose starts, Docker creates them root-owned and the socket
cannot be created.

# edited messages
Photos that Telegram delivers apart from their text (a long text comes first, the
photos follow as a separate message with no caption) still reach the answer: Janet
starts over when they are sent within 20 seconds of the message she is answering.

Editing a message updates its record in the chat history. An edit never produces
an answer, and a sent answer is final. If Janet is answering from a history that
includes the edited message, she starts over, so what she sends reflects the edit
(`server/edits.py`). Images and files her tools produce are held until then and
sent together with the answer.

The relay forwards edits only for bots with `"forward_edits": 1` in its
`bots.json`; GPT_AID_BOT has it, with `"num_threads": 8`. The bot answers in the
background, so the relay's threads are only busy for a moment per message, and
it runs at most two answers at a time (`MAX_CONCURRENT_ANSWERS`).

# images
`generate_image` draws with Nano Banana 3 (`gemini-nano-banana-3`) through
Vertex AI, always at 2K, the size of a Telegram HQ photo. It takes up to 14 input
images, and a reply to a picture or file the bot sent brings that file back to
work on. Besides a picture it makes, when asked:
* a transparent PNG (a cutout, or an asset drawn with no background);
* the layers of one image: an opaque background with the objects removed, then
  one transparent PNG per object, back to front, all the same size, so they stack
  back into the original in any editor;
* an editable SVG with live text, plus a PNG preview.

Transparent PNGs, layers and SVGs go to the chat as files: Telegram would turn a
photo into a JPEG and lose the transparency. Layers and SVGs take about a minute
and cost several images.

Vertex needs a service account with the Vertex AI User role. Put its JSON key in
`.env`, base64-encoded on one line (`base64 -w0 key.json`), as
`VERTEX_SA_JSON_B64`. Nano Banana 3 runs only in location `global`, the default.
Without the key the tool uses `GEMINI_API_KEY` and Nano Banana Pro
(`gemini-3-pro-image`), which makes plain pictures only. To roll back on Vertex,
set `GEMINI_IMAGE_MODEL=gemini-3-pro-image` and recreate the container.

An SVG, one the bot made or one a user sends as a file, is edited as text and
converted to PNG in the sandbox, never in the head: an uploaded SVG is untrusted
input. The image has `resvg_py` and the DejaVu fonts for that (Latin, Cyrillic,
Georgian).

# kindle books
Janet can send a book to the Kindle: an article, a report, study notes, homework
from photos, or a file she is given, written as one HTML document. A Kindle server
([mcp-kindle](https://github.com/format37/mcp-kindle)) turns it into an EPUB,
renders its diagrams (Mermaid, PlantUML, D2, Graphviz) and formulas, draws a
cover and e-mails the book to the one Kindle it is set up for. The book is built
while Janet answers, so she sees the lint report and the first ten pages and can
correct the document; it is e-mailed only when her answer is sent, so an answer
that is thrown away after an edit mails nothing.

Put the server's MCP endpoint and one of its `MCP_TOKENS` in `.env`:
```
KINDLE_MCP_URL=https://host/kindle/
KINDLE_MCP_TOKEN=...
```
Without the URL the bot has no such tool. The server has one Kindle, so who may
send to it is a list: the Telegram user ids in `data/kindle_users.txt`, one per
line, or the admins of `data/admins.txt` when there is no such file. The file is
read on every message, so a change needs no restart. The tool goes by the sender:
a listed user has it in a private chat and in any group.

# tests
`tests/` runs the real app with a fake Telegram bot and a fake model: no Docker,
no Telegram, no OpenAI.
```
python3 -m venv .venv && .venv/bin/pip install -r server/requirements.txt pytest
.venv/bin/python -m pytest tests -q
```

# root documents and photos mounting
":" are not suported in mouting therefore we need to remove user_id from mounting procedure:
```
sudo mount --bind "/user_id:token" "/mnt/token"
```
To provide mounting after reboot:
```
echo '"/user_id:TOKEN" /mnt/TOKEN none bind 0 0' | sudo tee -a /etc/fstab
```
# read access to the mounted files
The Telegram local server writes those files as root. Give uid 1000 (`appuser`
inside the container) read access with an ACL — the container itself holds no
capability and runs with `no-new-privileges`:
```
sudo setfacl -R  -m u:1000:rX /mnt/$BOT_TOKEN_WITHOUT_PREFIX
sudo setfacl -R -d -m u:1000:rX /mnt/$BOT_TOKEN_WITHOUT_PREFIX
```
The second line sets the *default* ACL so files created later inherit it. Verify
with a freshly sent photo — the bot must still describe it. If new files come out
unreadable anyway, `getfacl` one of them: a restrictive umask in telegram-bot-api
can zero the ACL mask, and the fallback is to restore `cap_add: DAC_READ_SEARCH`
plus the `setcap` lines in `server/Dockerfile`.

# the model
Janet runs on OpenAI's Responses API (`server/llm.py`). Put a key from
[platform.openai.com](https://platform.openai.com/api-keys) in `.env` as
`OPENAI_API_KEY`; compose refuses to start without it.

The API is billed per token. Prices per 1M tokens (2026-12-31):

| Model | Input | Cached input | Cache write | Output |
|:--|--:|--:|--:|--:|
| `gpt-6.3-astra` (default) | $8 | $0.40 | $10 | $40 |
| `gpt-6.2-sol` | $2 | $0.10 | $2.50 | $10 |
| `gpt-6-luna` | $0.10 | $0.01 | $0.125 | $0.50 |

The default is `primary_model` in `config.json`; a chat switches by asking Janet.
Each answer sends the chat's history, up to `token_limit` tokens of it, and that is
most of the bill. Lowering `token_limit` makes answers cheaper, but the records over
it are **deleted** the next time each chat is answered. Every answer logs what it
used: `./logs.sh | grep Usage:`. Set a monthly budget for the project at OpenAI.

A ChatGPT subscription cannot be used instead: its terms forbid answering other
people's requests with one person's plan.
