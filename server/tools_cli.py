#!/usr/bin/env python3
"""
CLI interface for bot tools, callable from Claude agent via Bash.

Usage:
    python3 /server/tools_cli.py <tool_name> '<json_args>'

Examples:
    python3 /server/tools_cli.py wolfram_alpha '{"query": "solve x^2+1=0"}'
    python3 /server/tools_cli.py web_search '{"query": "latest AI news"}'
    python3 /server/tools_cli.py generate_image '{"prompt": "a cat", "chat_id": 123, "message_id": 456}'
    python3 /server/tools_cli.py remember '{"chat_id": 123, "note": "prefers short replies"}'

Every tool that takes a chat_id is pinned to the conversation the request came
from: panthera.py exports PANTHERA_CHAT_ID into the CLI environment and
check_chat_id() below refuses anything else, so a prompt injection cannot write
another chat's memory, prompt or images.
"""
import sys
import json
import os
import asyncio
import threading
import httpx
import telebot
from telebot.formatting import escape_markdown
from google import genai
from google.genai import types
import mimetypes
import base64
from dataclasses import dataclass

import memory

# Configure Telegram bot API to use local server
server_api_uri = 'http://localhost:8081/bot{0}/{1}'
telebot.apihelper.API_URL = server_api_uri
server_file_url = 'http://localhost:8081'
telebot.apihelper.FILE_URL = server_file_url

with open('config.json') as f:
    config = json.load(f)

bot = telebot.TeleBot(config['TOKEN'])


def check_chat_id(chat_id):
    """Refuse a chat_id that is not the one this turn belongs to.

    PANTHERA_CHAT_ID is set by panthera.py for every model turn. It is absent
    when an operator runs a tool by hand, and then no restriction applies.
    """
    given = str(chat_id).strip()
    expected = os.environ.get('PANTHERA_CHAT_ID', '').strip()
    if expected and given != expected:
        raise PermissionError(
            f'chat_id {given} does not belong to this conversation ({expected}); refused'
        )
    return given


async def wolfram_alpha(query):
    """Query Wolfram|Alpha for math/science."""
    appid = os.getenv("WOLFRAM_ALPHA_APPID") or os.getenv("WOLFRAM_ALPHA_APP_ID")
    if not appid:
        return "Wolfram|Alpha is not configured: missing WOLFRAM_ALPHA_APPID."

    try:
        params = {
            "appid": appid,
            "input": query,
            "output": "json",
            "format": "plaintext",
            "reinterpret": "true",
        }
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get("https://api.wolframalpha.com/v2/query", params=params)
            resp.raise_for_status()
            data = resp.json()

        qr = data.get("queryresult", {})
        if not qr.get("success"):
            err = qr.get("error") or {}
            msg = err.get("msg") or qr.get("didyoumeans") or "query was not successful"
            return f"Wolfram|Alpha could not answer: {msg}"

        pods = qr.get("pods", []) or []
        preferred = {"result", "results", "solutions", "solution", "root", "roots",
                     "definite integral", "derivative"}
        lines, tail = [], []
        for pod in pods:
            title = (pod.get("title") or "").strip()
            subpods = pod.get("subpods", []) or []
            texts = [sp.get("plaintext", "").strip() for sp in subpods
                     if sp.get("plaintext", "").strip()]
            if not texts:
                continue
            entry = f"{title}: {texts[0]}" if title else texts[0]
            if title.lower() in preferred:
                lines.append(entry)
            else:
                tail.append(entry)

        output = "\n".join(lines + tail).strip()
        return output if output else "No plaintext results."
    except Exception as e:
        return f"Wolfram|Alpha error: {e}"


IMAGE_MODEL_VERTEX = "gemini-nano-banana-3"        # Nano Banana 3 (2026-12-10): Vertex AI, location `global` only
IMAGE_MODEL_DEVELOPER = "gemini-3-pro-image"       # Nano Banana 3 is not on the Developer API; Nano Banana Pro is

# One size for every picture: what a Telegram HQ photo shows, and the most that
# layers and SVG take. A 2K 4:3 picture is 2336x1752, a 4.3 MB JPEG, drawn in
# 15 s (measured 2026-12-10).
IMAGE_SIZE = "2K"
# The ratios the API takes as a preset; any other is an HTTP 400. Without one
# the model picks from the prompt, and an edit keeps its input's ratio.
ASPECT_RATIOS = ('1:1', '3:2', '2:3', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9',
                 '21:9', '1:4', '4:1', '1:8', '8:1')
# Input images in one request. The model reads PNG, JPEG, WebP, HEIC and HEIF;
# not SVG.
MAX_INPUT_IMAGES = 14
# What the tool makes, besides a picture (measured 2026-12-10 at 2K):
# transparent: a PNG with alpha. layers: one input image split into an opaque
# background plate and a transparent PNG per subject, back to front (4 PNGs of
# 4-12 MB, 66 s). svg: an SVG with live text and its raster layers inlined
# (11 MB), then a PNG preview (64 s; the docs say it can take minutes).
OUTPUTS = ('image', 'transparent', 'layers', 'svg')
# The decomposition request, as Google's docs word it; the model's prompt
# follows it with the subjects, bottom to top.
DECOMPOSE = ('Decompose this image into separate raster layers in back-to-front order: '
             'first return one opaque inpainted background plate with the foreground '
             'subjects removed, then return each foreground subject as its own separate '
             'image with a transparent background, preserving canvas alignment.')
# The docs ask for at least 300 s for SVG layering.
SVG_TIMEOUT_MS = 300_000

# Telegram turns every photo into a JPEG and refuses one over 10 MB. A 4K PNG
# from Gemini is 16–24 MB, so it is encoded here first (see as_telegram_photo).
TELEGRAM_PHOTO_MAX_BYTES = 10 * 1024 * 1024


class ImageRequestError(ValueError):
    """A request refused before the paid call; the message tells the model what to do."""


@dataclass
class ImageFile:
    """One file of a generated result, as it goes to the chat."""
    kind: str                       # 'photo' or 'document'
    data: bytes
    filename: str
    caption: str | None = None      # MarkdownV2


def genai_client():
    """The Gemini client to use, and the image model name that goes with it.

    Vertex AI when a service account is configured (VERTEX_SA_JSON_B64: the
    key file, base64-encoded), otherwise the Developer API with GEMINI_API_KEY.
    Vertex is the only Google door open from the production host: the
    Developer API refuses that address for every project, paid or free, with
    "User location is not supported", and no billing state changes it
    (measured 2026-09-06). The Developer API path stays for hosts it does
    accept.
    """
    sa_b64 = os.environ.get("VERTEX_SA_JSON_B64", "").strip()
    if sa_b64:
        from google.oauth2 import service_account
        info = json.loads(base64.b64decode(sa_b64))
        creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        project = os.environ.get("VERTEX_PROJECT", "").strip() or info.get("project_id")
        location = os.environ.get("VERTEX_LOCATION", "").strip() or "global"
        client = genai.Client(vertexai=True, project=project, location=location, credentials=creds)
        return client, os.environ.get("GEMINI_IMAGE_MODEL", "").strip() or IMAGE_MODEL_VERTEX
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("neither VERTEX_SA_JSON_B64 nor GEMINI_API_KEY is configured")
    return genai.Client(api_key=api_key), os.environ.get("GEMINI_IMAGE_MODEL", "").strip() or IMAGE_MODEL_DEVELOPER


def as_telegram_photo(image_data):
    """Bytes Telegram accepts as a photo: a JPEG when the original is too big.

    Telegram re-encodes photos to JPEG anyway, so nothing is lost; an image
    that already fits is passed through untouched.
    """
    if len(image_data) <= TELEGRAM_PHOTO_MAX_BYTES:
        return image_data
    import io
    from PIL import Image
    with Image.open(io.BytesIO(image_data)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=92, optimize=True)
    return buf.getvalue()


def _is_svg(path, data):
    """Whether a file is an SVG, whatever its name says."""
    if mimetypes.guess_type(path)[0] == 'image/svg+xml':
        return True
    head = data[:1024].lstrip(b'\xef\xbb\xbf \t\r\n').lower()
    return head.startswith(b'<svg') or (head.startswith(b'<?xml') and b'<svg' in head)


def input_parts(file_list):
    """The input images as request parts, refusing what the model cannot read."""
    if len(file_list) > MAX_INPUT_IMAGES:
        raise ImageRequestError(
            f'{len(file_list)} input images: the image model takes at most {MAX_INPUT_IMAGES}.')
    parts = []
    for path in file_list:
        with open(path, 'rb') as f:
            data = f.read()
        if _is_svg(path, data):
            raise ImageRequestError(
                f'{path} is an SVG, which the image model cannot read. Convert it to PNG '
                f'in the sandbox (run_command) and pass the PNG instead.')
        mime_type, _ = mimetypes.guess_type(path)
        if not mime_type or not mime_type.startswith('image/'):
            mime_type = 'image/jpeg'
        parts.append(types.Part.from_bytes(mime_type=mime_type, data=data))
    return parts


def image_config(aspect_ratio=None, output='image'):
    """The request's config: 2K, the aspect ratio only when one is asked for,
    and what `output` needs."""
    if output not in OUTPUTS:
        raise ImageRequestError(f'output {output!r} is not one of {", ".join(OUTPUTS)}.')
    if aspect_ratio and aspect_ratio not in ASPECT_RATIOS:
        raise ImageRequestError(
            f'aspect_ratio {aspect_ratio!r} is not one of {", ".join(ASPECT_RATIOS)}; '
            f'describe any other ratio in the prompt instead.')
    image = {'image_size': IMAGE_SIZE}
    if aspect_ratio:
        image['aspect_ratio'] = aspect_ratio
    config = {'response_modalities': ['IMAGE', 'TEXT']}
    png = types.ImageConfigImageOutputOptions(mime_type='image/png')
    if output == 'transparent':
        image.update(background=types.Background.TRANSPARENT, image_output_options=png)
    elif output == 'layers':
        # No background setting: TRANSPARENT would clear the background plate too.
        image['image_output_options'] = png
        config['thinking_config'] = types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH)
    elif output == 'svg':
        image['task'] = types.ImageTask.SVG_LAYERING
        config['http_options'] = types.HttpOptions(timeout=SVG_TIMEOUT_MS)
    return types.GenerateContentConfig(image_config=types.ImageConfig(**image), **config)


def _name(value):
    return getattr(value, 'name', None) or str(value)


def read_response(response):
    """([(mime type, bytes)], text) of a response: every image, in order.

    Thought parts are skipped, and so are parts that carry neither an image nor
    text (Nano Banana 3 sends some with only a thought signature). Raises,
    naming the reason, when the model did not finish with STOP.
    """
    candidates = response.candidates or []
    if not candidates:
        feedback = response.prompt_feedback
        if feedback and feedback.block_reason:
            detail = f': {feedback.block_reason_message}' if feedback.block_reason_message else ''
            raise RuntimeError(f'the request was blocked ({_name(feedback.block_reason)}){detail}')
        raise RuntimeError('the model returned no answer')
    candidate = candidates[0]
    if candidate.finish_reason != types.FinishReason.STOP:
        detail = f': {candidate.finish_message}' if candidate.finish_message else ''
        raise RuntimeError(f'the model stopped with {_name(candidate.finish_reason)}{detail}')
    pictures, texts = [], []
    parts = candidate.content.parts if candidate.content and candidate.content.parts else []
    for part in parts:
        if part.thought:
            continue
        if part.inline_data and part.inline_data.data:
            pictures.append((part.inline_data.mime_type or '', part.inline_data.data))
        elif part.text and part.text.strip():
            texts.append(part.text.strip())
    text = '\n'.join(texts) or None
    if not pictures:
        said = f'; the model said: {text[:500]}' if text else ''
        raise RuntimeError(f'No image data returned{said}')
    return pictures, text


def _caption(text):
    """A MarkdownV2 spoiler with what the model said, or else the prompt."""
    return f"||{escape_markdown(text[:1000])}||"


def _extension(data):
    if data[:3] == b'\xff\xd8\xff':
        return 'jpg'
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return 'png'
    return 'webp' if data[8:12] == b'WEBP' else 'png'


def _plural(n, word):
    return f'{n} {word}' if n == 1 else f'{n} {word}s'


def image_files(pictures, caption_text, output='image'):
    """(files for the chat, a note for the model) of the pictures of a response.

    A picture goes as a photo; a PNG that carries transparency or layers, and
    an SVG, as a document, since Telegram would flatten a photo to JPEG. The
    caption rides on the first file. Encoding a big PNG is seconds of work:
    call this in a thread.
    """
    caption = _caption(caption_text)
    if output == 'svg':
        marked = [(mime == 'image/svg+xml' or _is_svg('', data), data) for mime, data in pictures]
        svgs = [data for is_svg, data in marked if is_svg]
        previews = [data for is_svg, data in marked if not is_svg]
        files = []
        if previews:
            preview = as_telegram_photo(previews[0])
            files.append(ImageFile('photo', preview, f'preview.{_extension(preview)}', caption))
        if not svgs:
            return files, ('The model returned no SVG this time, only its PNG preview, which '
                           'will be sent to the chat as a photo with your reply. Tell the user.')
        svg = svgs[0]
        files.append(ImageFile('document', svg, 'image.svg', None if files else caption))
        return files, (f'An SVG ({_plural(svg.count(b"<text"), "text element")}, '
                       f'{_plural(svg.count(b"<image"), "raster layer")}) and its PNG preview '
                       f'were generated. The preview will be sent as a photo and image.svg as a '
                       f'file, with your reply.')

    files = []
    for i, (_, data) in enumerate(pictures, 1):
        first = caption if i == 1 else None
        if output == 'image':
            photo = as_telegram_photo(data)
            stem = 'image' if len(pictures) == 1 else f'image-{i}'
            files.append(ImageFile('photo', photo, f'{stem}.{_extension(photo)}', first))
        else:
            stem = f'layer-{i}' if output == 'layers' else (
                'image' if len(pictures) == 1 else f'image-{i}')
            files.append(ImageFile('document', data, f'{stem}.{_extension(data)}', first))
    n = len(files)
    if output == 'layers':
        note = (f'{_plural(n, "layer")} generated, back to front: layer-1.png is the background '
                f'plate, then one per subject. They will be sent to the chat as PNG files with '
                f'your reply.')
    elif output == 'transparent':
        note = (f'{_plural(n, "transparent PNG")} generated. '
                f'{"It" if n == 1 else "They"} will be sent to the chat as '
                f'{"a file" if n == 1 else "files"} (a photo would lose the transparency) '
                f'with your reply.')
    elif n == 1:
        note = 'Image generated. It will be sent to the chat with your reply.'
    else:
        note = f'{n} images generated. They will be sent to the chat with your reply.'
    return files, note


async def make_image(prompt, file_list=None, aspect_ratio=None, output='image'):
    """(files, note): what Gemini draws for a prompt, ready for the chat.

    Raises ImageRequestError, before any paid call, for a request the model
    cannot take, and any other exception when the call fails.
    """
    file_list = list(file_list or [])
    config = image_config(aspect_ratio, output)
    request = prompt
    if output == 'layers':
        if len(file_list) != 1:
            raise ImageRequestError('layers splits one image: pass exactly one in file_list.')
        request = f'{DECOMPOSE} {prompt}'
    if output == 'svg' and len(file_list) > 1:
        raise ImageRequestError('svg draws from the prompt, or converts one image: pass at most '
                                'one in file_list.')
    parts = await asyncio.to_thread(input_parts, file_list)
    client, model = genai_client()
    contents = [types.Content(role='user', parts=parts + [types.Part.from_text(text=request)])]

    # Off the event loop: the call takes 15-70 s, and on the loop it froze
    # every chat for that long (2026-09-10..16: the log went silent for
    # 37-42 s per image, and a group message sat unread for 35 s).
    response = await asyncio.to_thread(
        client.models.generate_content,
        model=model,
        contents=contents,
        config=config,
    )
    pictures, text = read_response(response)
    return await asyncio.to_thread(image_files, pictures, text or prompt, output)


def remember_inline_photo(chat_id, file_id):
    """Keep a sent photo's file_id for inline queries (@bot photo)."""
    image_dir = f"data/users/{chat_id}/images"
    os.makedirs(image_dir, exist_ok=True)
    with open(os.path.join(image_dir, file_id), 'w') as f:
        f.write("")


async def generate_image(prompt, chat_id, message_id, file_list=None, aspect_ratio=None,
                         output='image'):
    """Generate images with Gemini and send them to the Telegram chat at once.

    The operator's entry point. The model's generate_image tool (bot_tools)
    holds the files for its answer instead.
    """
    check_chat_id(chat_id)
    try:
        files, _ = await make_image(prompt, file_list, aspect_ratio, output)
        for item in files:
            # The message being answered may be gone by the time an image is
            # ready; losing the image over that is worse than losing the link.
            common = dict(chat_id=int(chat_id), reply_to_message_id=int(message_id),
                          caption=item.caption, parse_mode='MarkdownV2',
                          allow_sending_without_reply=True)
            if item.kind == 'photo':
                sent = await asyncio.to_thread(bot.send_photo, photo=item.data, **common)
                remember_inline_photo(chat_id, sent.photo[-1].file_id)
            else:
                await asyncio.to_thread(bot.send_document, document=item.data,
                                        visible_file_name=item.filename, **common)
        return f"Sent to the chat: {', '.join(item.filename for item in files)}"
    except Exception as e:
        return f"Image generation failed: {e}"


# Matplotlib makes no promise about threads; the tool renders in a worker thread.
_formula_lock = threading.Lock()


def formula_png(formula):
    """A LaTeX math formula rendered as PNG bytes."""
    import io
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure

    formula = formula.strip()
    if not (formula.startswith('$') and formula.endswith('$')):
        formula = f'${formula}$'

    with _formula_lock:
        fig = Figure(facecolor='white')
        fig.text(0.5, 0.5, formula, ha='center', va='center',
                 fontsize=18, color='black')
        buf = io.BytesIO()
        fig.savefig(buf, dpi=200, format='png', bbox_inches='tight', pad_inches=0.3)
    return buf.getvalue()


async def render_math(formula, chat_id, message_id):
    """Render a LaTeX math formula as PNG image and send to Telegram chat."""
    check_chat_id(chat_id)
    try:
        bot.send_photo(
            chat_id=int(chat_id),
            photo=formula_png(formula),
            reply_to_message_id=int(message_id),
            allow_sending_without_reply=True,
        )
        return "Math formula rendered and sent as image"
    except Exception as e:
        return f"Math rendering failed: {e}"


async def update_system_prompt(chat_id, new_prompt):
    """Update the system prompt for a chat."""
    check_chat_id(chat_id)
    os.makedirs('./data/custom_prompts', exist_ok=True)
    with open(f'./data/custom_prompts/{chat_id}.txt', 'w') as f:
        f.write(new_prompt)
    return "System prompt updated"


async def reset_system_prompt(chat_id):
    """Reset the system prompt for a chat."""
    check_chat_id(chat_id)
    path = f'./data/custom_prompts/{chat_id}.txt'
    if os.path.exists(path):
        os.remove(path)
    return "System prompt reset: ok"


# Models a chat can switch to (the set_model tool), and what each is for.
# All five run on the CLI of sdk 0.2.184 (2.1.327, checked 2026-11-18).
# Fable 5.2 needs CLI 2.1.290 or newer: sdk 0.2.159 (2.1.281) answers it with
# an API error 400, so do not lower the pin in requirements.txt below that.
MODELS = {
    'claude-opus-5-5': 'Opus 5.5: for complex work and everyday tasks',
    'claude-fable-5-2': 'Fable 5.2: the newest and most capable, for your toughest challenges',
    'claude-fable-5-1': 'Fable 5.1: the previous Fable',
    'claude-sonnet-5-5': 'Sonnet 5.5: most efficient for simpler tasks',
    'claude-haiku-5-5': 'Haiku 5.5: fastest for quick answers',
}
# Effort levels the CLI takes (`--effort`); every model above runs all five
# (Fable 5.2 checked at each, 2026-11-18).
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
DEFAULT_EFFORT = 'high'


def primary_model():
    """The default model: `primary_model` in config.json."""
    return config.get('primary_model', 'claude-fable-5-1')


def _chat_setting(kind, chat_id, allowed):
    """data/{kind}/{chat_id}.txt if it holds an allowed value, else None."""
    try:
        with open(f'./data/{kind}/{chat_id}.txt') as f:
            value = f.read().strip()
    except FileNotFoundError:
        return None
    return value if value in allowed else None


def _set_chat_setting(kind, chat_id, value, allowed):
    """Store one of `allowed` for this chat; it applies from the next answer on."""
    check_chat_id(chat_id)
    value = (value or '').strip().lower()
    if value not in allowed:
        raise ValueError(f'{kind} must be one of {", ".join(allowed)}')
    os.makedirs(f'./data/{kind}', exist_ok=True)
    with open(f'./data/{kind}/{chat_id}.txt', 'w') as f:
        f.write(value)
    return value


def get_model(chat_id):
    """This chat's model (data/model/{chat_id}.txt), or the default."""
    return _chat_setting('model', chat_id, MODELS) or primary_model()


def set_model(chat_id, model):
    return _set_chat_setting('model', chat_id, model, MODELS)


def get_effort(chat_id):
    """This chat's effort level (data/effort/{chat_id}.txt), or DEFAULT_EFFORT."""
    return _chat_setting('effort', chat_id, EFFORTS) or DEFAULT_EFFORT


def set_effort(chat_id, effort):
    return _set_chat_setting('effort', chat_id, effort, EFFORTS)


async def remember(chat_id, note):
    """Append one note to this chat's long-term memory."""
    check_chat_id(chat_id)
    return memory.remember(chat_id, note)


async def forget(chat_id, pattern):
    """Drop notes matching `pattern` ('*' clears the whole memory)."""
    check_chat_id(chat_id)
    return memory.forget(chat_id, pattern)


async def replace_memory(chat_id, content):
    """Rewrite the whole memory, for condensing it."""
    check_chat_id(chat_id)
    return memory.replace_memory(chat_id, content)


TOOLS = {
    "wolfram_alpha": wolfram_alpha,
    "generate_image": generate_image,
    "render_math": render_math,
    "update_system_prompt": update_system_prompt,
    "reset_system_prompt": reset_system_prompt,
    "remember": remember,
    "forget": forget,
    "replace_memory": replace_memory,
}


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(f"Usage: python3 tools_cli.py <tool_name> '<json_args>'")
        print(f"Available tools: {', '.join(TOOLS.keys())}")
        sys.exit(1)

    tool_name = sys.argv[1]
    if tool_name not in TOOLS:
        print(f"Unknown tool: {tool_name}. Available: {', '.join(TOOLS.keys())}")
        sys.exit(1)

    args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    try:
        result = asyncio.run(TOOLS[tool_name](**args))
    except (PermissionError, ValueError, TypeError) as e:
        # Report refusals and bad arguments as a readable line the model can act
        # on, not a traceback. Non-zero exit keeps it visible as a failure.
        print(f'{tool_name} failed: {e}')
        sys.exit(1)
    print(result)
