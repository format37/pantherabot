"""Books for the Kindle: built while Janet answers, e-mailed when the answer is sent."""
import asyncio
import json

import httpx
import pytest

from conftest import ALICE, GROUP, GUEST, OWNER, Background, message, park, records, wait_until

import kindle

HTML = '<h1>One</h1><p>Text.</p>'
PAGE = 'QUJD'                    # a page image, as base64


class FakeKindle:
    """Stands in for the Kindle server: MCP in HTTP POSTs, answered as JSON.

    `calls` are the tool calls in order. `fail[tool]` makes that tool raise,
    `say[tool]` replaces its answer. `during(tool)` runs before a tool answers.
    """

    def __init__(self):
        self.calls = []
        self.fail = {}
        self.say = {}
        self.documents = {}
        self.sessions = 0
        self.during = None

    def install(self, monkeypatch):
        monkeypatch.setenv('KINDLE_MCP_URL', 'https://kindle.test/kindle')
        monkeypatch.setenv('KINDLE_MCP_TOKEN', 'test-token')
        monkeypatch.setattr(kindle, 'TRANSPORT', httpx.MockTransport(self.handle))
        monkeypatch.setattr(kindle, 'POLL_SECONDS', 0.01)
        return self

    def tools(self, name=None):
        return [tool for tool, _ in self.calls if name in (None, tool)]

    def handle(self, request):
        assert str(request.url) == 'https://kindle.test/kindle/'
        if request.method == 'DELETE':
            return httpx.Response(200)
        assert request.headers['authorization'] == 'Bearer test-token'
        rpc = json.loads(request.content)
        if rpc['method'] == 'initialize':
            self.sessions += 1
            return httpx.Response(
                200, headers={'mcp-session-id': f's{self.sessions}'},
                json={'jsonrpc': '2.0', 'id': rpc['id'],
                      'result': {'protocolVersion': '2025-06-18'}})
        assert request.headers['mcp-session-id'] == f's{self.sessions}'
        if rpc['method'] == 'notifications/initialized':
            return httpx.Response(202)
        tool, args = rpc['params']['name'], rpc['params']['arguments']
        self.calls.append((tool, args))
        if self.during:
            self.during(tool)
        if tool in self.fail:
            result = {'content': [{'type': 'text', 'text':
                                   f'Error executing tool {tool}: {self.fail[tool]}'}],
                      'isError': True}
        else:
            content = self.say[tool] if tool in self.say else getattr(self, tool)(**args)
            if isinstance(content, str):
                content = [{'type': 'text', 'text': content}]
            result = {'content': content, 'isError': False}
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': rpc['id'], 'result': result})

    def create_book(self, title, notes):
        return f'book_id: book-{len(self.tools("create_book")):012x}\ntitle:   {title}\n\nworkflow...'

    def set_document(self, book_id, html):
        self.documents[book_id] = html
        return f'Stored {len(html)} chars for {book_id}.'

    def generate_images(self, book_id, prompts, names, kind):
        n = len(self.tools('generate_images'))
        name = 'cover.jpg' if n == 1 else f'cover-{n}.jpg'
        return (f'Stored 1 image(s) in {book_id}:\n  {name}  848x1264  124 KB  '
                f'https://kindle.test/kindle/assets/{book_id}/{name}\nReference them in the HTML.')

    def preview_book(self, book_id, pages, cover):
        return [{'type': 'text', 'text': f"Preview of 'x' ({book_id})\n  LINT — clean.\n"
                                         f'  2 of 9 page image(s) follow.'},
                {'type': 'image', 'data': PAGE, 'mimeType': 'image/jpeg'},
                {'type': 'image', 'data': PAGE, 'mimeType': 'image/jpeg'}]

    def send_book(self, book_id, cover, title):
        return f"Sent '{title}' (12 KB) to someone@kindle.com.\nEPUB also at: https://kindle.test/x"

    def get_job(self, job_id):
        return f'preview: done in 95s. Call book_status(book_id).'


@pytest.fixture
def fake(env, monkeypatch):
    return FakeKindle().install(monkeypatch)


def book_tool(env, outbox, chat_id=OWNER):
    return env.bot_tools.build_tools(chat_id, 1, outbox, kindle_enabled=True)['send_to_kindle'].handler


def tools_of(env, call):
    """The tools of an attempt, as panthera builds them for the model."""
    return env.bot_tools.build_tools(call.chat_id, call.message_id, call.kwargs['outbox'],
                                     kindle_enabled=call.kwargs['kindle_enabled'])


def run(handler, **args):
    args = {'title': 'Tides', 'html': HTML, 'cover': 'a lighthouse', **args}
    result = asyncio.run(handler(args))
    return result['content'][0]['text'], bool(result.get('is_error')), result['content'][1:]


def test_the_tool_goes_by_the_sender_in_any_chat(env, client, monkeypatch):
    def asked(chat_id, sender, expected):
        message_id = 10 + len(env.llm.calls)
        text = 'hello' if chat_id > 0 else '/* hello'
        client.post('/message', json=message(chat_id, message_id, text, sender=sender))
        call = env.llm.calls[-1]
        assert call.kwargs.get('kindle_enabled', False) is expected
        assert ('## Kindle' in call.system_prompt) is expected
        tools = tools_of(env, call) if call.tools_enabled else {}
        assert ('send_to_kindle' in tools) is expected

    asked(OWNER, OWNER, False)                          # no Kindle server is set
    FakeKindle().install(monkeypatch)
    # No list of users: the admins, wherever they write.
    asked(OWNER, OWNER, True)
    asked(GROUP, OWNER, True)                           # 2026-12-14: asked for in a group
    asked(ALICE, ALICE, False)
    asked(GROUP, ALICE, False)
    owner = env.llm.calls[1].system_prompt
    assert 'send_to_kindle' in owner and r'\frac' in owner and r'no \\ line breaks' in owner

    # A list takes the place of the admins. It grants books, not the tools.
    (env.path / 'data' / 'kindle_users.txt').write_text(f'{ALICE}\n{GUEST}\n')
    asked(ALICE, ALICE, True)
    asked(GROUP, ALICE, True)
    asked(OWNER, OWNER, False)
    asked(GROUP, GUEST, False)
    assert env.llm.calls[-1].tools_enabled is False


def test_a_book_is_built_with_the_answer_and_mailed_when_it_is_sent(env, client, fake):
    seen = []

    async def script(call):
        tools = tools_of(env, call)
        result = await tools['send_to_kindle'].handler(
            {'title': '  Tides  ', 'html': HTML, 'cover': 'a lighthouse'})
        seen.append((result, fake.tools(), list(env.events)))
        return 'It is on its way.'

    env.llm.script = script
    client.post('/message', json=message(OWNER, 10, 'send it to my kindle'))

    result, built, events_then = seen[0]
    assert built == ['create_book', 'set_document', 'generate_images', 'preview_book']
    assert events_then == []
    text = result['content'][0]['text']
    assert 'LINT — clean.' in text and '"Tides" is built' in text
    assert result['content'][1:] == [{'type': 'image', 'mimeType': 'image/jpeg', 'data': PAGE}] * 2
    assert fake.calls[0] == ('create_book', {'title': 'Tides', 'notes': kindle.NOTES})
    assert fake.calls[2][1] == {'book_id': 'book-000000000001', 'prompts': ['a lighthouse'],
                                'names': ['cover'], 'kind': 'cover'}
    assert fake.calls[3][1] == {'book_id': 'book-000000000001', 'pages': '1-10', 'cover': 'cover.jpg'}
    # Sent with the answer: the book by e-mail, and to the chat the text alone.
    assert fake.calls[4:] == [('send_book', {'book_id': 'book-000000000001', 'cover': 'cover.jpg',
                                             'title': 'Tides'})]
    assert [(e['kind'], e['text']) for e in env.events] == [('rich', 'It is on its way.')]


def test_a_discarded_attempt_mails_no_book(env, client, fake):
    async def script(call):
        if call.index == 0:
            tools = tools_of(env, call)
            await tools['send_to_kindle'].handler({'title': 'Tides', 'html': HTML, 'cover': 'c'})
            await park(call)
        return 'What book?'

    env.llm.script = script
    asking = Background(client, '/message', message(OWNER, 10, 'send it to my kindle'))
    assert wait_until(lambda: fake.tools('preview_book'))
    client.post('/edited_message', json=message(OWNER, 10, 'never mind', edit_date=1758000100))
    assert wait_until(lambda: env.llm.calls[0].cancelled, timeout=5)
    asking.join()
    assert [e['text'] for e in env.events] == ['What book?']
    assert fake.tools('send_book') == []


def test_a_corrected_document_replaces_the_book(env, fake):
    outbox = []
    handler = book_tool(env, outbox)
    run(handler)
    run(handler, html='<h1>One</h1><p>Corrected.</p>')
    assert fake.tools() == ['create_book', 'set_document', 'generate_images', 'preview_book',
                            'set_document', 'preview_book']       # same workspace, same cover
    assert fake.documents == {'book-000000000001': '<h1>One</h1><p>Corrected.</p>'}
    assert [(b.book_id, b.cover) for b in outbox] == [('book-000000000001', 'cover.jpg')]

    run(handler, cover='a stormy sea')                             # another cover is drawn
    assert [b.cover for b in outbox] == ['cover-2.jpg']
    run(handler, title='Second book')                              # another title: another book
    assert [(b.book_id, b.title) for b in outbox] == [
        ('book-000000000001', 'Tides'), ('book-000000000002', 'Second book')]


def test_a_book_that_does_not_build_is_an_error_and_nothing_is_mailed(env, fake):
    outbox = []
    handler = book_tool(env, outbox)
    fake.fail['preview_book'] = 'diagram block #1 (mermaid): Parse error on line 2'
    text, is_error, pages = run(handler)
    assert is_error and pages == [] and outbox == []
    assert text == ('The book was not built: diagram block #1 (mermaid): Parse error on line 2 '
                    'Nothing will be sent to the Kindle.')

    del fake.fail['preview_book']
    run(handler)
    assert len(outbox) == 1
    fake.fail['preview_book'] = 'diagram block #1 (mermaid): Parse error on line 2'
    assert run(handler)[1]              # the correction broke it: the earlier build goes too
    assert outbox == []


def test_diagram_and_formula_sources_reach_the_server_escaped(env, fake):
    html = ('<h1>A < B</h1><p>if a<b then <b>bold</b></p>'
            '<pre class="mermaid">\nflowchart TD\n  A["one<br/>two"] --> B\n  B --&gt; C\n</pre>'
            '<p>and <span class="math inline">a<b</span>, <code class="math">x>y</code></p>'
            '<PRE CLASS="plantuml">A -> B : <<create>></PRE><pre class="mathematics">a<b</pre>')
    run(book_tool(env, []), html=html)
    assert fake.documents['book-000000000001'] == (
        '<h1>A < B</h1><p>if a<b then <b>bold</b></p>'
        '<pre class="mermaid">\nflowchart TD\n  A["one&lt;br/&gt;two"] --&gt; B\n  B --&gt; C\n</pre>'
        '<p>and <span class="math inline">a&lt;b</span>, <code class="math">x&gt;y</code></p>'
        '<PRE CLASS="plantuml">A -&gt; B : &lt;&lt;create&gt;&gt;</PRE><pre class="mathematics">a<b</pre>')


def test_a_cover_that_is_not_drawn_does_not_stop_the_book(env, fake):
    outbox = []
    fake.say['generate_images'] = 'Error: GEMINI_API_KEY is not configured on this server.'
    text, is_error, pages = run(book_tool(env, outbox))
    assert not is_error and len(pages) == 2
    assert 'The cover was not drawn (GEMINI_API_KEY is not configured on this server.)' in text
    assert [b.cover for b in outbox] == ['']
    assert fake.calls[-1][1]['cover'] == ''

    fake.say['generate_images'] = 'Stored 0 image(s) in b:\n  (no assets yet)\n1 failed:\n  [0] blocked: SAFETY'
    assert 'The cover was not drawn (blocked: SAFETY)' in run(book_tool(env, []))[0]


def test_a_build_that_went_to_the_background_is_waited_for(env, fake):
    polls = iter(['preview:b: still running (95s elapsed). Poll again.',
                  'preview:b: done in 130s. Call book_status(book_id).'])
    fake.say['preview_book'] = 'Still building the preview.\njob_id: job-1\nPoll with get_job("job-1")'
    fake.get_job = lambda job_id: next(polls)
    outbox = []
    text, is_error, pages = run(book_tool(env, outbox))
    assert not is_error and pages == [] and len(outbox) == 1
    assert 'its preview took too long to show' in text
    assert fake.calls[-2:] == [('get_job', {'job_id': 'job-1'})] * 2

    fake.get_job = lambda job_id: 'preview:b: FAILED after 100s — out of memory'
    text, is_error, _ = run(book_tool(env, []))
    assert is_error and 'FAILED after 100s — out of memory' in text


def test_a_long_book_comes_from_a_file_in_the_working_directory(env, fake):
    (env.work / str(OWNER)).mkdir()
    (env.work / str(OWNER) / 'book.html').write_text('<h1>Глава</h1>', encoding='utf-8')
    handler = book_tool(env, [])
    assert not run(handler, html='', path='book.html')[1]
    assert fake.documents == {'book-000000000001': '<h1>Глава</h1>'}

    for args, expected in (({'path': '/etc/passwd'}, 'outside this chat'),
                           ({'path': 'missing.html'}, 'no such file'),
                           ({'html': '  '}, 'nothing to send'),
                           ({'title': ' '}, 'the title is empty'),
                           ({'html': 'x' * (kindle.MAX_HTML_CHARS + 1)}, 'too long for a book')):
        text, is_error, _ = run(handler, **{'html': '', **args})
        assert is_error and expected in text, text
    assert len(fake.tools('create_book')) == 1


def test_a_book_that_is_not_mailed_is_told_in_the_answer(env, client, fake):
    fake.fail['send_book'] = 'EPUB is 30 MB but the outbound mail limit is 24 MB.'

    async def script(call):
        tools = tools_of(env, call)
        await tools['send_to_kindle'].handler({'title': 'Tides', 'html': HTML, 'cover': 'c'})
        return 'It is on its way.'

    env.llm.script = script
    client.post('/message', json=message(OWNER, 10, 'send it to my kindle'))
    expected = ('It is on its way.\n\n⚠️ The book "Tides" was not sent to the Kindle: '
                'EPUB is 30 MB but the outbound mail limit is 24 MB.')
    assert [e['text'] for e in env.events] == [expected]
    assert records(env, OWNER)[-1]['text'] == expected

    def unreachable(request):
        raise httpx.ConnectError('connection refused')

    env.events.clear()
    seen = []

    async def script(call):
        tools = tools_of(env, call)
        await tools['send_to_kindle'].handler({'title': 'Tides', 'html': HTML, 'cover': 'c'})
        kindle.TRANSPORT = httpx.MockTransport(unreachable)     # the server goes away
        seen.append(await tools['send_to_kindle'].handler(
            {'title': 'Other', 'html': HTML, 'cover': 'c'}))
        return 'It is on its way.'

    env.llm.script = script
    client.post('/message', json=message(OWNER, 11, 'again'))
    assert seen[0]['is_error'] and 'did not answer (ConnectError' in seen[0]['content'][0]['text']
    assert env.events[-1]['text'] == ('It is on its way.\n\n⚠️ The book "Tides" may not have '
                                      'reached the Kindle: its server did not answer (ConnectError).')


def test_the_token_refused_and_an_sse_answer(env, fake):
    refused = httpx.MockTransport(lambda request: httpx.Response(401, json={'detail': 'Unauthorized'}))
    kindle.TRANSPORT = refused
    text, is_error, _ = run(book_tool(env, []))
    assert is_error and 'refused the bot\'s token (KINDLE_MCP_TOKEN)' in text

    body = 'event: message\ndata: {"jsonrpc": "2.0", "id": 7, "result": {"ok": 1}}\n\n'
    response = httpx.Response(200, headers={'content-type': 'text/event-stream'}, text=body)
    assert kindle._reply(response, 7) == {'jsonrpc': '2.0', 'id': 7, 'result': {'ok': 1}}


def test_help_names_the_books_only_where_they_exist(env, client, fake):
    for chat_id in (OWNER, ALICE):
        client.post('/message', json=message(chat_id, 10, '/help'))
    owner, alice = [e['text'] for e in env.events]
    assert '• Books for the Kindle' in owner and 'Kindle' not in alice
