"""The head's in-process MCP tools — the bot's "head", holding every secret.

Layer 2 of the hardening plan: the model gets no Bash and no Read. Anything that
needs a secret (Telegram token, Gemini key, Wolfram id, the chat's data) runs
here, inside the FastAPI process, as an MCP tool. Anything that runs code the
model wrote goes to the sandbox container through `run_command`.

The server is rebuilt per request by :func:`create_bot_server`, with chat_id and
message_id captured in closures. The model therefore has no way to name another
chat: there is no chat_id parameter on any tool.

Tools never send to the chat themselves. What they produce goes to the
attempt's outbox and is sent with the answer, only once the answer has passed
the pre-send check for edits (edits.py): an attempt that is thrown away takes
its images with it. A book for the Kindle waits there too (kindle.Book).
"""
import asyncio
import base64
import io
import logging
import mimetypes
import os
from dataclasses import dataclass

import httpx
from claude_agent_sdk import create_sdk_mcp_server, tool

import kindle
import memory
import research
import tools_cli

logger = logging.getLogger(__name__)

SANDBOX_SOCKET = os.environ.get('SANDBOX_SOCKET', '/run/sandbox/exec.sock')
SANDBOX_TOKEN = os.environ.get('SANDBOX_TOKEN', '')
WORK_ROOT = os.environ.get('SANDBOX_WORK_ROOT', '/work')

# Telegram's local file store, mounted read-only. Empty when unset, which just
# means view_image/send_file only accept the chat's scratch directory.
TELEGRAM_FILES_ROOT = (
    f"/{os.environ['BOT_TOKEN_WITHOUT_PREFIX']}"
    if os.environ.get('BOT_TOKEN_WITHOUT_PREFIX') else ''
)

# What view_image reads from disk, and what it decodes: a small file can hold a
# huge picture, and its pixels are unpacked in memory at up to four bytes each,
# on a host with no swap. A 2K background plate from generate_image's layers is
# a 12 MB PNG (2026-12-10); a reply to it brings it back to be viewed.
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
# What reaches the model of an image. The CLI scales a tool result's image to
# 2000 px a side and re-encodes it (measured, CLI of SDK 0.2.159); the model
# reads about 3.75 megapixels (the Claude 5 family: 2576 px on the long edge).
# An image within both passes the CLI as it is, so it is encoded only once.
VIEW_MAX_SIDE = 2000
VIEW_MAX_PIXELS = 3_750_000
# The CLI passes a tool result on as one line of JSON that holds the image
# twice, as base64, and the SDK ends the answer when a line is over its buffer,
# 1 MB by default. A 930 KB photo, 500 KB after the CLI's own scaling, made a
# line of 1.33 MB (2026-10-06). 360 KB of image is 0.98 MB of line, so
# view_image fits the default by itself; panthera.SDK_MAX_BUFFER_BYTES raises
# the buffer as well.
VIEW_MAX_BYTES = 360 * 1024
# The formats the API takes, and the only decoders opened on a user's file.
VIEW_FORMATS = {
    'JPEG': 'image/jpeg', 'PNG': 'image/png', 'GIF': 'image/gif', 'WEBP': 'image/webp',
}
MAX_SEND_BYTES = 45 * 1024 * 1024
# What one attempt may hold for the chat: the outbox stays in memory until the
# answer is sent, and the production host has no swap.
MAX_OUTBOX_BYTES = 64 * 1024 * 1024

TOOL_NAMES = [
    'run_command',
    'view_image',
    'send_file',
    'generate_image',
    'wolfram_alpha',
    'web_search',
    'deep_research',
    'render_math',
    'remember',
    'forget',
    'replace_memory',
    'update_system_prompt',
    'reset_system_prompt',
    'set_effort',
    'set_model',
    'send_to_kindle',     # served only to the senders of kindle.allowed()
]


@dataclass
class Outgoing:
    """A file for the chat, held until the answer is sent."""
    kind: str                       # 'photo' or 'document'
    data: bytes                     # taken when the tool ran
    filename: str
    caption: str | None = None
    parse_mode: str | None = None
    # Remember the sent photo's file_id for inline queries (@bot photo).
    cache_inline: bool = False


def _read_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def _text(message):
    return {'content': [{'type': 'text', 'text': str(message)}]}


def _error(message):
    return {'content': [{'type': 'text', 'text': str(message)}], 'is_error': True}


def work_dir(chat_id):
    return os.path.join(WORK_ROOT, str(chat_id))


def _resolve(path, chat_id):
    """Resolve a model-supplied path, or raise if it is outside what it may touch.

    Two roots only: Telegram's file store (photos the user sent) and this chat's
    scratch directory in the sandbox volume. Symlinks are resolved first, so a
    link planted from inside the sandbox cannot point out of them. A relative
    path means the working directory, which is what the sandbox shell was in.
    """
    roots = [r for r in (TELEGRAM_FILES_ROOT, work_dir(chat_id)) if r]
    if not os.path.isabs(path):
        path = os.path.join(work_dir(chat_id), path)
    real = os.path.realpath(path)
    for root in roots:
        root = os.path.realpath(root)
        if real == root or real.startswith(root + os.sep):
            return real
    raise PermissionError(
        f'path is outside this chat\'s files: {path} (allowed: {", ".join(roots)})'
    )


class CannotView(Exception):
    """An image file view_image cannot show; the message is for the model."""


def image_for_model(path):
    """(bytes, mime type, note) of an image file as the model should get it.

    A file within the VIEW_* limits goes through untouched. One with more
    pixels than reach the model, or more bytes than fit a tool result, is
    scaled down and re-encoded as JPEG; `note` then tells the model the size it
    sees and the size of the file. Decoding takes a moment: call this in a
    thread. Raises CannotView for a file that cannot be shown.
    """
    from PIL import Image, ImageOps

    with open(path, 'rb') as f:
        raw = f.read()
    try:
        im = Image.open(io.BytesIO(raw), formats=list(VIEW_FORMATS))
    except Exception as e:
        raise CannotView('not a JPEG, PNG, GIF or WebP image') from e
    try:
        with im:
            # MPO is the JPEG decoder's name for a JPEG with a second picture
            # after the first, as phones write them; it reads as a JPEG.
            mime = VIEW_FORMATS['JPEG' if im.format == 'MPO' else im.format]
            width, height = im.size
            if _view_scale(width, height) == 1 and len(raw) <= VIEW_MAX_BYTES:
                return raw, mime, None
            if mime == 'image/jpeg':
                # Decode a big JPEG at 1/2, 1/4 or 1/8: less memory, same result.
                scale = _view_scale(width, height)
                im.draft('RGB', (round(width * scale), round(height * scale)))
            if im.width * im.height > MAX_IMAGE_PIXELS:
                raise CannotView(f'{width}x{height} is too many pixels to decode')
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):    # stored on its side
                width, height = height, width
            data, size = _view_jpeg(ImageOps.exif_transpose(im))
    except CannotView:
        raise
    except Exception as e:
        logger.warning('view_image: cannot decode %s: %r', path, e)
        raise CannotView('the image is damaged or cannot be decoded') from e
    note = None
    if size != (width, height):
        note = f'Shown at {size[0]}x{size[1]}; the file is {width}x{height}.'
    return data, 'image/jpeg', note


def _view_scale(width, height):
    """The factor that brings an image within what reaches the model (1: it fits)."""
    return min(1, VIEW_MAX_SIDE / max(width, height),
               (VIEW_MAX_PIXELS / (width * height)) ** 0.5)


def _view_jpeg(im):
    """(JPEG bytes within VIEW_MAX_BYTES, (width, height)) of a decoded image."""
    from PIL import Image

    lanczos = Image.Resampling.LANCZOS
    if im.mode not in ('RGB', 'RGBA', 'L'):
        im = im.convert('RGBA' if 'transparency' in im.info or im.mode == 'LA' else 'RGB')
    scale = _view_scale(*im.size)
    if scale < 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), lanczos)
    if im.mode == 'RGBA':                    # JPEG has no alpha: onto white
        flat = Image.new('RGB', im.size, 'white')
        flat.paste(im, mask=im.getchannel('A'))
        im = flat
    # Pixels tell the model more than JPEG quality does: give up quality first,
    # down to 65, then as many pixels as the bytes over the budget call for.
    quality = 85
    while True:
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=quality, optimize=True)
        if buf.tell() <= VIEW_MAX_BYTES:
            return buf.getvalue(), im.size
        if quality > 65:
            quality -= 10
        else:
            shrink = max(0.5, 0.95 * (VIEW_MAX_BYTES / buf.tell()) ** 0.5)
            im = im.resize((max(1, round(im.width * shrink)), max(1, round(im.height * shrink))), lanczos)


async def sandbox_exec(chat_id, command, timeout):
    """POST to the sandbox over its Unix socket. It has no network of its own."""
    transport = httpx.AsyncHTTPTransport(uds=SANDBOX_SOCKET)
    async with httpx.AsyncClient(
        transport=transport, base_url='http://sandbox', timeout=timeout + 15
    ) as client:
        resp = await client.post(
            '/exec',
            json={'chat_id': str(chat_id), 'command': command, 'timeout': timeout},
            headers={'X-Sandbox-Token': SANDBOX_TOKEN},
        )
        resp.raise_for_status()
        return resp.json()


def build_tools(chat_id, message_id, outbox, kindle_enabled=False):
    """The bot's tools for one attempt, by name. chat_id/message_id live in closures.

    `kindle_enabled`: the sender of the message being answered may send books
    to the Kindle (kindle.allowed), so the attempt gets send_to_kindle.
    """
    chat_id = str(chat_id)
    message_id = str(message_id)

    def outbox_room():
        return MAX_OUTBOX_BYTES - sum(len(item.data) for item in outbox)

    def outbox_full(size):
        return _error(
            f'not sent: {size} more bytes would not fit with what this reply already '
            f'carries ({MAX_OUTBOX_BYTES - outbox_room()} of {MAX_OUTBOX_BYTES} bytes). '
            f'Send fewer or smaller files.'
        )

    @tool(
        'run_command',
        'Run a shell command (bash) in the sandbox and return its output. Use it '
        'to execute Python or any other code. The sandbox has python3 with '
        'pandas, numpy, matplotlib, pillow and resvg_py, a per-chat working '
        'directory, and read-only access to files the user sent. It has NO '
        'network access and cannot reach the bot\'s data or credentials. Files '
        'you write to the working directory can be delivered with send_file.',
        {
            'type': 'object',
            'properties': {
                'command': {'type': 'string', 'description': 'Shell command to run.'},
                'timeout': {
                    'type': 'integer',
                    'description': 'Seconds before the command is killed (max 120, default 60).',
                },
            },
            'required': ['command'],
        },
    )
    async def run_command(args):
        try:
            result = await sandbox_exec(chat_id, args['command'], int(args.get('timeout') or 60))
        except Exception as e:
            return _error(f'sandbox unavailable: {e}')

        parts = [f"rc={result['rc']}" + (' (timed out)' if result.get('timed_out') else '')]
        if result.get('stdout'):
            parts.append('stdout:\n' + result['stdout'])
        if result.get('stderr'):
            parts.append('stderr:\n' + result['stderr'])
        if not result.get('stdout') and not result.get('stderr'):
            parts.append('(no output)')
        return _text('\n'.join(parts))

    @tool(
        'view_image',
        'Look at an image file — a photo the user sent (paths appear in file_list) '
        'or one produced in the sandbox working directory. Returns the image itself.',
        {'path': str},
    )
    async def view_image(args):
        try:
            path = _resolve(args['path'], chat_id)
        except PermissionError as e:
            return _error(str(e))
        if not os.path.isfile(path):
            return _error(f'no such file: {args["path"]}')
        size = os.path.getsize(path)
        if size > MAX_IMAGE_BYTES:
            return _error(f'image is too large to view ({size} bytes, limit {MAX_IMAGE_BYTES})')

        try:
            data, mime, note = await asyncio.to_thread(image_for_model, path)
        except CannotView as e:
            return _error(f'cannot view {args["path"]}: {e}')
        content = [{
            'type': 'image', 'mimeType': mime,
            'data': base64.standard_b64encode(data).decode('ascii'),
        }]
        if note:
            content.append({'type': 'text', 'text': note})
        return {'content': content}

    @tool(
        'send_file',
        'Send a file from the sandbox working directory to the chat — a plot, a '
        'CSV, a rendered document. Images are sent as photos, everything else '
        '(an SVG too) as a document. The file reaches the chat with your reply, '
        'just before its text.',
        {
            'type': 'object',
            'properties': {
                'path': {'type': 'string', 'description': 'Path in the working directory.'},
                'caption': {'type': 'string', 'description': 'Optional caption.'},
            },
            'required': ['path'],
        },
    )
    async def send_file(args):
        try:
            path = _resolve(args['path'], chat_id)
        except PermissionError as e:
            return _error(str(e))
        if not os.path.isfile(path):
            return _error(f'no such file: {args["path"]}')
        size = os.path.getsize(path)
        if size > MAX_SEND_BYTES:
            return _error(f'file is too large to send ({size} bytes)')
        if size > outbox_room():
            return outbox_full(size)

        caption = (args.get('caption') or '')[:1000] or None
        mime, _ = mimetypes.guess_type(path)
        # Telegram refuses a photo over 10 MB; such an image goes as a document.
        # So does an SVG: it is text to edit, and Telegram takes no SVG photo.
        as_photo = (bool(mime and mime.startswith('image/'))
                    and mime != 'image/svg+xml'
                    and size <= tools_cli.TELEGRAM_PHOTO_MAX_BYTES)
        name = os.path.basename(path)
        try:
            # The bytes are taken now: a later command may overwrite the file.
            data = await asyncio.to_thread(_read_bytes, path)
        except OSError as e:
            return _error(f'could not read the file: {e}')
        if len(data) > outbox_room():   # another tool call may have filled it meanwhile
            return outbox_full(len(data))
        outbox.append(Outgoing('photo' if as_photo else 'document', data, name, caption))
        return _text(f'{name} will be sent to the chat with your reply.')

    @tool(
        'generate_image',
        'Generate an image with Gemini (Nano Banana 3, 2K) for the chat. Use '
        'whenever the user asks to generate, create, draw or edit an image. The '
        'result reaches the chat with your reply, just before its text.',
        {
            'type': 'object',
            'properties': {
                'prompt': {'type': 'string', 'description': 'What to draw, or what to do with the input images.'},
                'file_list': {
                    'type': 'array', 'items': {'type': 'string'},
                    'description': f'Optional input images to edit or compose, at most '
                                   f'{tools_cli.MAX_INPUT_IMAGES}. With several, refer to '
                                   f'them in the prompt as image 1, image 2, ... in this order.',
                },
                'aspect_ratio': {
                    'type': 'string', 'enum': list(tools_cli.ASPECT_RATIOS),
                    'description': 'Only when the user asks for a shape. Omitted, the model '
                                   'picks one from the prompt, and an edit keeps the input\'s.',
                },
                'output': {
                    'type': 'string', 'enum': list(tools_cli.OUTPUTS),
                    'description': (
                        'image (default): a picture, sent as a photo. '
                        'transparent: a PNG with a transparent background, drawn from the '
                        'prompt or cut out of an input photo ("extract the X"), sent as a file. '
                        'layers: split exactly one input image into a background plate and '
                        'one transparent PNG per subject; name the subjects in the prompt, '
                        'bottom to top. '
                        'svg: an editable layered SVG with live text, from the prompt or '
                        'converted from one input image, sent as a file with a PNG preview. '
                        'layers and svg cost several images and take a minute or more: only '
                        'when the user asks for them.'),
                },
            },
            'required': ['prompt'],
        },
    )
    async def generate_image(args):
        files = args.get('file_list') or []
        try:
            files = [_resolve(p, chat_id) for p in files]
        except PermissionError as e:
            return _error(str(e))
        if outbox_room() < tools_cli.TELEGRAM_PHOTO_MAX_BYTES:
            return outbox_full(tools_cli.TELEGRAM_PHOTO_MAX_BYTES)
        try:
            items, note = await tools_cli.make_image(
                args['prompt'], files, args.get('aspect_ratio') or None,
                args.get('output') or 'image')
        except tools_cli.ImageRequestError as e:
            return _error(str(e))
        except Exception as e:
            return _text(f'Image generation failed: {e}')
        size = sum(len(item.data) for item in items)
        if size > outbox_room():
            return outbox_full(size)
        for item in items:
            outbox.append(Outgoing(item.kind, item.data, item.filename, item.caption,
                                   parse_mode='MarkdownV2', cache_inline=item.kind == 'photo'))
        return _text(note)

    @tool(
        'wolfram_alpha',
        'Ask Wolfram|Alpha — math, science, unit conversions, equations, factual lookups.',
        {'query': str},
    )
    async def wolfram_alpha(args):
        return _text(await tools_cli.wolfram_alpha(query=args['query']))

    @tool(
        'render_math',
        'Render a LaTeX formula as a PNG for the chat. Rarely needed — Telegram '
        'renders $...$ and $$...$$ natively in your replies.',
        {'formula': str},
    )
    async def render_math(args):
        try:
            png = await asyncio.to_thread(tools_cli.formula_png, args['formula'])
        except Exception as e:
            return _text(f'Math rendering failed: {e}')
        if len(png) > outbox_room():
            return outbox_full(len(png))
        outbox.append(Outgoing('photo', png, 'formula.png'))
        return _text('Formula rendered. It will be sent to the chat with your reply.')

    @tool(
        'remember',
        'Save one short, self-contained note in this chat\'s long-term memory. Use '
        'it when the user asks you to remember, save or keep something in mind. '
        'Notes survive /reset.',
        {'note': str},
    )
    async def remember(args):
        try:
            return _text(memory.remember(chat_id, args['note']))
        except memory.MemoryError_ as e:
            return _error(str(e))

    @tool(
        'forget',
        'Drop notes from this chat\'s memory. Pass the text to match, or "*" to '
        'clear everything.',
        {'pattern': str},
    )
    async def forget(args):
        try:
            return _text(memory.forget(chat_id, args['pattern']))
        except memory.MemoryError_ as e:
            return _error(str(e))

    @tool(
        'replace_memory',
        'Rewrite this chat\'s whole memory, one note per line. Use it to condense '
        'an oversized memory, after the user agrees.',
        {'content': str},
    )
    async def replace_memory(args):
        try:
            return _text(memory.replace_memory(chat_id, args['content']))
        except memory.MemoryError_ as e:
            return _error(str(e))

    @tool(
        'update_system_prompt',
        'Replace this chat\'s system prompt. Only when the user explicitly asks to '
        'change how you behave in this chat.',
        {'new_prompt': str},
    )
    async def update_system_prompt(args):
        return _text(await tools_cli.update_system_prompt(
            chat_id=chat_id, new_prompt=args['new_prompt'],
        ))

    @tool(
        'web_search',
        'Search the web and get a grounded answer with its sources (Perplexity '
        'Pro Search, a few seconds). Use it for recent events, current prices, '
        'news, documentation, or anything that needs up-to-date facts. Cite the '
        'sources it returns as links in your reply.',
        {
            'type': 'object',
            'properties': {
                'query': {'type': 'string', 'description': 'The question or search, as a full sentence.'},
            },
            'required': ['query'],
        },
    )
    async def web_search(args):
        if not research.enabled():
            return _error('web search is not configured (no PERPLEXITY_API_KEY)')
        query = (args.get('query') or '').strip()
        if not query:
            return _error('the query is empty')
        try:
            return _text(await asyncio.to_thread(research.search, query))
        except Exception as e:
            return _error(f'web search failed: {type(e).__name__}: {e}')

    @tool(
        'deep_research',
        'Start an exhaustive web research (Perplexity deep research: dozens '
        'of sources, a long cited report). It takes 3-10 minutes and runs on its '
        'own after your reply ends: the report is posted in this chat as a file '
        'and you are then asked to present it. Do not wait or poll for it. Use it '
        'only when the user asks for research, a report, or a thorough '
        'comparison; a question needs web_search.',
        {
            'type': 'object',
            'properties': {
                'request': {
                    'type': 'string',
                    'description': 'What to research, in full: the question, the scope, '
                                   'the angles to cover, the language of the report.',
                },
                'reasoning_effort': {
                    'type': 'string',
                    'enum': list(research.EFFORTS),
                    'description': 'low, medium (default) or high: depth against time and cost.',
                },
            },
            'required': ['request'],
        },
    )
    async def deep_research(args):
        try:
            return _text(research.start(
                chat_id, message_id, args.get('request'),
                args.get('reasoning_effort') or 'medium',
            ))
        except ValueError as e:
            return _error(str(e))

    @tool(
        'set_effort',
        'Set how hard you think in this chat, from the next message on: low, '
        'medium, high (the default), xhigh or max. Only when the user asks for '
        'it. Then tell the user the model and the effort the result names.',
        {
            'type': 'object',
            'properties': {
                'effort': {'type': 'string', 'enum': list(tools_cli.EFFORTS)},
            },
            'required': ['effort'],
        },
    )
    async def set_effort(args):
        old = tools_cli.get_effort(chat_id)
        try:
            effort = tools_cli.set_effort(chat_id, args.get('effort'))
        except ValueError as e:
            return _error(str(e))
        return _text(f'Effort in this chat: {effort} (was {old}), from the next message on; '
                     f'this reply still runs at {old}. Model: {tools_cli.get_model(chat_id)}.')

    @tool(
        'set_model',
        'Switch the model you run on in this chat, from the next message on. '
        'Only when the user asks for it. The models: '
        + '; '.join(f'{model} ({about})' for model, about in tools_cli.MODELS.items())
        + '. Then tell the user the model and the effort the result names.',
        {
            'type': 'object',
            'properties': {
                'model': {'type': 'string', 'enum': list(tools_cli.MODELS)},
            },
            'required': ['model'],
        },
    )
    async def set_model(args):
        old = tools_cli.get_model(chat_id)
        try:
            model = tools_cli.set_model(chat_id, args.get('model'))
        except ValueError as e:
            return _error(str(e))
        return _text(f'Model in this chat: {model} (was {old}), from the next message on; '
                     f'this reply still runs on {old}. Effort: {tools_cli.get_effort(chat_id)}.')

    @tool(
        'reset_system_prompt',
        'Restore this chat\'s default system prompt.',
        {'type': 'object', 'properties': {}, 'required': []},
    )
    async def reset_system_prompt(args):
        return _text(await tools_cli.reset_system_prompt(chat_id=chat_id))

    @tool(
        'send_to_kindle',
        'Make a book of an HTML document and e-mail it to the Kindle. The book is '
        'built and checked now, and e-mailed when your reply is sent. Returns the '
        'build report, with lint findings, and the first pages as images. Calling '
        'it again with the same title replaces the book.',
        {
            'type': 'object',
            'properties': {
                'title': {'type': 'string',
                          'description': 'The book\'s name in the Kindle library: 2-3 words, no date.'},
                'html': {'type': 'string',
                         'description': 'The whole book as one HTML document; every <h1> starts a chapter.'},
                'path': {'type': 'string',
                         'description': 'Instead of html: an HTML file in the working directory.'},
                'cover': {'type': 'string',
                          'description': 'The picture on the cover: a concrete subject, no text.'},
            },
            'required': ['title', 'cover'],
        },
    )
    async def send_to_kindle(args):
        title = ' '.join((args.get('title') or '').split())
        if not title:
            return _error('the title is empty')
        html = args.get('html') or ''
        if args.get('path'):
            try:
                path = _resolve(args['path'], chat_id)
            except PermissionError as e:
                return _error(str(e))
            if not os.path.isfile(path):
                return _error(f'no such file: {args["path"]}')
            if os.path.getsize(path) > 4 * kindle.MAX_HTML_CHARS:
                return _error(f'the file is too large for a book ({os.path.getsize(path)} bytes)')
            try:
                html = (await asyncio.to_thread(_read_bytes, path)).decode('utf-8')
            except (OSError, UnicodeDecodeError) as e:
                return _error(f'could not read the file as UTF-8 text: {e}')
        if not html.strip():
            return _error('nothing to send: pass the document as html, or as path')
        if len(html) > kindle.MAX_HTML_CHARS:
            return _error(f'the document is too long for a book ({len(html)} characters, '
                          f'limit {kindle.MAX_HTML_CHARS})')

        def earlier():
            return next((item for item in outbox
                         if isinstance(item, kindle.Book) and item.title == title), None)

        def failed(why):
            # The earlier book's document is replaced by now: it cannot go either.
            if earlier() is not None:
                outbox.remove(earlier())
            return _error(f'{why} Nothing will be sent to the Kindle.')

        try:
            book, report, pages = await kindle.build(
                title, html, ' '.join((args.get('cover') or '').split()), earlier())
        except kindle.KindleError as e:
            return failed(f'The book was not built: {e}')
        except Exception as e:
            logger.error(f'send_to_kindle: {type(e).__name__}: {e}')
            return failed(f'The Kindle server did not answer ({type(e).__name__}: {e}).')
        if earlier() is not None:
            outbox.remove(earlier())
        outbox.append(book)
        content = [{'type': 'text', 'text': (
            f'{report}\n\n"{title}" is built. It will be e-mailed to the Kindle when your '
            f'reply is sent. If the report or the pages show something wrong, call '
            f'send_to_kindle again with the corrected document and the same title.')}]
        content += [{'type': 'image', 'mimeType': mime, 'data': data} for mime, data in pages]
        return {'content': content}

    tools = [
        run_command, view_image, send_file, generate_image, wolfram_alpha,
        web_search, deep_research, render_math, remember, forget, replace_memory,
        update_system_prompt, reset_system_prompt, set_effort, set_model,
    ]
    if kindle_enabled:
        tools.append(send_to_kindle)
    return {t.name: t for t in tools}


def create_bot_server(chat_id, message_id, outbox, kindle_enabled=False):
    """Build the per-request MCP server; files the tools produce go to `outbox`."""
    return create_sdk_mcp_server(
        name='bot', version='1.0.0',
        tools=list(build_tools(chat_id, message_id, outbox, kindle_enabled).values()),
    )
