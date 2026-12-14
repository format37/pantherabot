"""Books for the Kindle, through the Kindle server (github.com/format37/mcp-kindle).

That server turns an HTML document into an EPUB (it renders the diagrams and
the formulas and draws the cover) and e-mails it to the one Kindle it is set up
for. It speaks MCP over HTTP and nothing else, so this module is a small MCP
client of its own: JSON-RPC in HTTP POSTs, a session per job. No MCP server is
attached to the model; it gets one tool, `send_to_kindle` (bot_tools.py).

A book has two steps, as a file for the chat has. `build()` runs while the
model answers: it stores the document, has the cover drawn and builds the EPUB,
so that an error, the lint report and the first pages reach the model, which
can still correct the document. `send()` runs when the answer is sent
(server.send_books): an attempt that is thrown away (edits.py) leaves a
workspace on the server, which prunes it, and nothing on the Kindle.

The server has one Kindle, so who may send to it is a list of Telegram user
ids: data/kindle_users.txt, or the admins when there is no such file
(`allowed()`). The tool goes by the sender, in any chat, as every tool does: on
2026-12-14 the admin asked for a book in a group, and the rule of that
morning, the admin's private chat only, left Janet with no such tool there.
"""
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, replace

import httpx

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = '2025-06-18'
CONNECT_SECONDS = 15
# The server answers a slow build with a job id after 90 s (MCP_SOFT_TIMEOUT_S).
BUILD_CALL_SECONDS = 200
# Building the EPUB once more and handing it to Gmail has no such limit.
SEND_SECONDS = 300
# A build that went to the background on the server is polled this often, this long.
POLL_SECONDS = 5
BUILD_SECONDS = 600
# The pages the model looks at: the cover and what follows. Four did not reach
# the one diagram of a 13-page book, which was wrong (2026-12-14).
PREVIEW_PAGES = '1-10'
# The CLI passes a tool result on as one line that holds each image twice
# (panthera.SDK_MAX_BUFFER_BYTES): this much is a line of about 4 MB. A page is
# a grayscale JPEG of 25..100 KB.
MAX_PAGES_BASE64 = 2_000_000
# Room for pictures: a photo from the chat goes into a book as a data: URI.
MAX_HTML_CHARS = 8_000_000
USERS_FILE = 'data/kindle_users.txt'
NOTES = 'Janet (Telegram bot)'

# For tests: an httpx transport that stands in for the server.
TRANSPORT = None

# Appended to the system prompt of the answers that have the tool.
INSTRUCTIONS = """

## Kindle
send_to_kindle makes a book of an HTML document and e-mails it to the Kindle: the one
device this bot is connected to, its owner's. Use it when the user asks to send something
to the Kindle (на киндл, в читалку) or asks for a book for it: an article, a report, study
notes, homework, a summary of this chat. A PDF is not a substitute: a request for the
Kindle is a call of this tool. Write the whole document yourself, in the language the
user reads:
- One HTML document. Every <h1> starts a chapter; what comes before the first one becomes
  a Preface. Style with style="..." attributes only: <style>, <script> and external
  images are dropped. Tables (8 columns at most), <figure>, <blockquote>, <dl>, <sup>,
  <sub> and inline <svg> all work.
- A diagram is its source in <pre class="mermaid">, <pre class="plantuml">,
  <pre class="d2"> or <pre class="graphviz">: the server draws it. Never draw one in
  ASCII. In a PlantUML sequence diagram use "note over X" instead of a message from X
  to itself.
- Math is LaTeX in <span class="math">...</span> (inline) or <pre class="math">...</pre>
  (display), one expression per element, with no $ signs. It is a subset of TeX: \\frac,
  \\sqrt, \\sum, \\int, \\left, \\right, \\text, Greek letters and the usual symbols; no
  \\begin{...} environments and no \\\\ line breaks, so give each line of a derivation its
  own element. Never leave $...$ in the text.
- The screen is black-and-white e-ink: tell things apart by line style, shape and labels,
  never by colour alone.
- title is 2-3 words with no date. cover describes the picture on the cover; it has no
  text on it.
- Retype what a photo shows as text, tables and formulas: that reads best on e-ink. A
  picture that must stay a picture (a drawing, a figure of a problem) goes in as a data:
  URI: in the sandbox make it grayscale, at most 1200 px a side, a JPEG, and write the HTML
  file there with <img src="data:image/jpeg;base64,..." alt="...">; then pass path.
For a long book write the HTML to a file in the working directory with run_command (in
parts, if needed) and pass path instead of html.
The tool builds the book and returns a report with lint findings and the first pages as
images: look at them. If the build fails, or something is wrong, correct the document and
call the tool again with the same title: it replaces the book. The book is e-mailed when
your reply is sent, and reaches the device a few minutes later: say that it is on its way,
with a line on what is in it."""


class KindleError(Exception):
    """What the Kindle server refused or could not do; the message is for the model."""


@dataclass
class Book:
    """A book built on the Kindle server, waiting in an attempt's outbox to be e-mailed."""
    book_id: str
    title: str
    cover: str = ''             # the cover's file name on the server; '' for none
    cover_prompt: str = ''
    # An outbox item's bytes (bot_tools.MAX_OUTBOX_BYTES): the book stays on the server.
    data: bytes = b''


def enabled():
    return bool(os.environ.get('KINDLE_MCP_URL', '').strip())


def users():
    """The Telegram user ids that may send books: USERS_FILE, or else the admins."""
    for path in (USERS_FILE, 'data/admins.txt'):
        try:
            with open(path) as f:
                return set(f.read().split())
        except OSError:
            continue
    return set()


def allowed(user_id):
    """Whether this sender may send books to the Kindle: the server is set, and they are listed."""
    return enabled() and user_id is not None and str(user_id) in users()


class Session:
    """One MCP session with the Kindle server."""

    def __init__(self, read_seconds=BUILD_CALL_SECONDS):
        self._read_seconds = read_seconds
        self._url = os.environ.get('KINDLE_MCP_URL', '').strip().rstrip('/') + '/'
        self._last_id = 0
        self._http = None

    async def __aenter__(self):
        headers = {'Accept': 'application/json, text/event-stream'}
        token = os.environ.get('KINDLE_MCP_TOKEN', '').strip()
        if token:
            headers['Authorization'] = f'Bearer {token}'
        self._http = httpx.AsyncClient(
            headers=headers, transport=TRANSPORT,
            timeout=httpx.Timeout(CONNECT_SECONDS, read=self._read_seconds),
        )
        try:
            response, result = await self._request('initialize', {
                'protocolVersion': PROTOCOL_VERSION, 'capabilities': {},
                'clientInfo': {'name': 'pantherabot', 'version': '1'},
            })
            if response.headers.get('mcp-session-id'):
                self._http.headers['Mcp-Session-Id'] = response.headers['mcp-session-id']
            self._http.headers['MCP-Protocol-Version'] = (
                result.get('protocolVersion') or PROTOCOL_VERSION)
            await self._post({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        except BaseException:
            await self._http.aclose()
            raise
        return self

    async def __aexit__(self, *exc):
        try:
            if 'Mcp-Session-Id' in self._http.headers:
                await self._http.delete(self._url, timeout=CONNECT_SECONDS)
        except Exception:
            pass                    # the server drops an idle session by itself
        finally:
            await self._http.aclose()

    async def _post(self, payload):
        response = await self._http.post(self._url, json=payload)
        if response.status_code in (401, 403):
            raise KindleError('the Kindle server refused the bot\'s token (KINDLE_MCP_TOKEN)')
        response.raise_for_status()
        return response

    async def _request(self, method, params):
        self._last_id += 1
        request_id = self._last_id
        response = await self._post(
            {'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params})
        message = _reply(response, request_id)
        if 'error' in message:
            raise KindleError(message['error'].get('message') or str(message['error']))
        return response, message.get('result') or {}

    async def call(self, tool, **arguments):
        """A tool's content blocks. Raises KindleError with what the tool said went wrong."""
        _, result = await self._request('tools/call', {'name': tool, 'arguments': arguments})
        content = result.get('content') or []
        text = _text(content)
        # A tool reports a failure either way: by raising, or as a result that says "Error:".
        if result.get('isError') or text.startswith('Error:'):
            for prefix in (f'Error executing tool {tool}:', 'Error:'):
                text = text.removeprefix(prefix).strip()
            raise KindleError(text or f'{tool} failed')
        return content

    async def text(self, tool, **arguments):
        return _text(await self.call(tool, **arguments))


# The elements the server renders from source: diagrams and formulas.
_SOURCES = re.compile(
    r'(<(pre|span|div|code)\s+class="(?:mermaid|plantuml|uml|puml|d2|graphviz|dot|math)'
    r'(?:\s[^"]*)?"\s*>)(.*?)(</\2\s*>)', re.S | re.I)


def escape_sources(html):
    """The document with < and > escaped inside its diagram and formula sources.

    The server reads the document as HTML before it renders them, so a raw
    `<br/>` in a Mermaid label or `a<b` in a formula is taken for a tag and
    lost: on 2026-12-14 a diagram's labels lost their line breaks and ran
    their words together. A source that is escaped already has no < or > left.
    """
    return _SOURCES.sub(
        lambda m: m[1] + m[3].replace('<', '&lt;').replace('>', '&gt;') + m[4], html)


def _reply(response, request_id):
    """The JSON-RPC answer to a request: the body, or its event in an SSE body."""
    if 'text/event-stream' not in response.headers.get('content-type', ''):
        return response.json()
    for line in response.text.splitlines():
        if line.startswith('data:'):
            message = json.loads(line[5:])
            if message.get('id') == request_id:
                return message
    raise KindleError('the Kindle server sent no answer')


def _text(content):
    return '\n'.join(b.get('text', '') for b in content if b.get('type') == 'text').strip()


async def _cover(kindle, book_id, prompt):
    """Have the server draw the cover; its file name there."""
    text = await kindle.text(
        'generate_images', book_id=book_id, prompts=[prompt], names=['cover'], kind='cover')
    drawn = re.search(r'^\s*(\S+\.(?:jpe?g|png|gif|webp))\s+\d+x\d+', text, re.M)
    if not drawn:
        failed = re.search(r'^\s*\[0\]\s*(.+)$', text, re.M)
        raise KindleError(failed.group(1) if failed else text[:300])
    return drawn.group(1)


async def _finished(kindle, job_id):
    """Wait for a build the server moved to the background."""
    deadline = time.monotonic() + BUILD_SECONDS
    while True:
        status = await kindle.text('get_job', job_id=job_id)
        if 'FAILED' in status:
            raise KindleError(status)
        if 'still running' not in status:
            return
        if time.monotonic() > deadline:
            raise KindleError(f'the book was not built in {BUILD_SECONDS} s')
        await asyncio.sleep(POLL_SECONDS)


async def build(title, html, cover_prompt, book=None):
    """Store a document on the Kindle server and build its book; nothing is e-mailed.

    Returns (Book, report, pages): the server's summary with its lint findings,
    and the first pages as (mime type, base64) for the model to look at. `book`
    is the one an earlier call of this attempt built under the same title: its
    workspace is reused, and its cover too unless the prompt changed. Raises
    KindleError when the book cannot be built (a diagram that does not
    compile, a formula the typesetter cannot read): the message says what to fix.
    """
    async with Session() as kindle:
        if book is None:
            created = await kindle.text('create_book', title=title, notes=NOTES)
            book_id = re.search(r'^book_id:\s*(\S+)', created, re.M)
            if not book_id:
                raise KindleError(f'the Kindle server opened no book: {created[:200]}')
            book = Book(book_id.group(1), title)
        else:
            book = replace(book)
        await kindle.text('set_document', book_id=book.book_id, html=escape_sources(html))

        notes = []
        if cover_prompt and (not book.cover or cover_prompt != book.cover_prompt):
            try:
                book.cover = await _cover(kindle, book.book_id, cover_prompt)
                book.cover_prompt = cover_prompt
            except KindleError as e:
                logger.warning(f'kindle: no cover for {book.book_id}: {e}')
                notes.append(f'The cover was not drawn ({e}): the book goes without one.')

        content = await kindle.call(
            'preview_book', book_id=book.book_id, pages=PREVIEW_PAGES, cover=book.cover)
        report = _text(content)
        job = re.search(r'^job_id:\s*(\S+)', report, re.M)
        if job:
            await _finished(kindle, job.group(1))
            report, content = 'The book is built; its preview took too long to show.', []

    pages, room = [], MAX_PAGES_BASE64
    for block in content:
        if block.get('type') == 'image' and len(block.get('data', '')) <= room:
            room -= len(block['data'])
            pages.append((block.get('mimeType') or 'image/jpeg', block['data']))
    logger.info(f'kindle: built {book.book_id} ({len(html)} chars, cover {book.cover or "none"}, '
                f'{len(pages)} pages shown)')
    return book, '\n'.join([report] + notes), pages


async def send(book):
    """E-mail a built book to the Kindle; the server's confirmation. Raises KindleError."""
    async with Session(read_seconds=SEND_SECONDS) as kindle:
        return await kindle.text(
            'send_book', book_id=book.book_id, cover=book.cover, title=book.title)
