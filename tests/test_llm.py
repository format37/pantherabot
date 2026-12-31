"""The model loop (llm.py) through the real OpenAI client, against a fake API."""
import base64
import io
import logging

import llm
from PIL import Image

from conftest import ALICE, GROUP, GUEST, OWNER, message
from fake_openai import call, reasoning, text

ERROR = 'I encountered an error while processing your request. Please try again later.'


def ask(env, client, question='hi'):
    client.post('/message', json=message(ALICE, 10, question))
    return [e['text'] for e in env.events if e['kind'] == 'rich']


def test_a_plain_answer(env, client, openai_api, caplog):
    openai_api.script = [[reasoning(), text('Hello, Alice')]]
    with caplog.at_level(logging.INFO):
        assert ask(env, client) == ['Hello, Alice']
    request, = openai_api.requests
    assert request['model'] == 'gpt-6.3-astra' and request['reasoning'] == {'effort': 'high'}
    assert request['store'] is False and request['stream'] is True
    developer, user = request['input']
    assert developer['role'] == 'developer' and 'Your name is Janet.' in developer['content']
    assert user['role'] == 'user' and 'message_text: hi' in user['content']
    assert ('Usage: gpt-6.3-astra effort=high requests=1 input=100 cached=60 '
            'cache_write=40 output=20 reasoning=15') in caplog.text


def test_every_tool_is_offered_with_a_schema(env, client, openai_api):
    ask(env, client)
    tools = {t['name']: t for t in openai_api.requests[0]['tools']}
    assert set(tools) == set(env.bot_tools.build_tools(ALICE, 1, [])) and len(tools) == 15
    for tool in tools.values():
        assert tool['type'] == 'function' and tool['strict'] is False and tool['description']
        schema = tool['parameters']
        assert schema['type'] == 'object'
        assert set(schema.get('required', ())) <= set(schema['properties'])
    # The {argument: type} shorthand of bot_tools.tool().
    assert tools['view_image']['parameters'] == {
        'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}


def test_tool_calls_run_in_order_and_go_back_with_the_reasoning(env, client, openai_api):
    openai_api.script = [
        [reasoning(), text('Saving that.', phase='commentary'),
         call('remember', {'note': 'likes tea'}, 'a'), call('remember', {'note': 'has a cat'}, 'b')],
        [text('Noted.', phase='final_answer')],
    ]
    # The progress note is not part of the answer.
    assert ask(env, client, 'remember it') == ['Noted.']
    notes = env.server.panthera.get_system_prompt(str(ALICE))
    assert notes.index('likes tea') < notes.index('has a cat')

    first, second = openai_api.requests
    assert second['input'][:2] == first['input']            # the cached prefix
    sent_back = second['input'][2:]
    assert [i['type'] for i in sent_back] == [
        'reasoning', 'message', 'function_call', 'function_call',
        'function_call_output', 'function_call_output']
    assert sent_back[0]['encrypted_content'] == 'SEALED'
    assert sent_back[1]['phase'] == 'commentary'
    assert [i['call_id'] for i in sent_back[4:]] == ['a', 'b']


def test_the_model_sees_an_image(env, client, openai_api):
    folder = env.work / str(ALICE)
    folder.mkdir()
    buf = io.BytesIO()
    Image.new('RGB', (64, 48), 'navy').save(buf, 'PNG')
    (folder / 'plot.png').write_bytes(buf.getvalue())
    openai_api.script = [[call('view_image', {'path': 'plot.png'})], [text('A navy square.')]]
    assert ask(env, client, 'what is it?') == ['A navy square.']
    image, = openai_api.requests[1]['input'][-1]['output']
    assert image['type'] == 'input_image'
    head, data = image['image_url'].split(',')
    assert head == 'data:image/png;base64' and base64.b64decode(data) == buf.getvalue()


def test_a_bad_call_is_told_to_the_model(env, client, openai_api):
    openai_api.script = [
        [call('no_such_tool', {}, 'a'), call('view_image', '{broken', 'b'),
         call('view_image', {}, 'c'), call('view_image', {'path': '/etc/passwd'}, 'd')],
        [text('Sorry.')],
    ]
    assert ask(env, client) == ['Sorry.']
    outputs = [i['output'][0]['text'] for i in openai_api.requests[1]['input'][-4:]]
    assert all(o.startswith('Error: ') for o in outputs)
    assert 'no_such_tool' in outputs[0] and 'missing path' in outputs[2]
    assert 'outside' in outputs[3]


def test_a_guest_gets_no_tools(env, client, openai_api):
    client.post('/message', json=message(GROUP, 10, '/* hello', sender=GUEST))
    request, = openai_api.requests
    assert 'tools' not in request and 'run_command' not in request['input'][0]['content']


def test_the_last_request_must_end_in_text(env, client, openai_api, monkeypatch):
    monkeypatch.setattr(llm, 'MAX_TURNS', 3)
    openai_api.script = [[call('forget', {'pattern': 'x'})]] * 2 + [[text('Enough.')]]
    assert ask(env, client) == ['Enough.']
    assert [r.get('tool_choice') for r in openai_api.requests] == [None, None, 'none']


def test_a_cut_off_answer_is_sent_as_far_as_it_got(env, client, openai_api):
    openai_api.script = [([text('The first half')], 'incomplete')]
    assert ask(env, client) == ['The first half']


def test_a_failure_is_an_error_message(env, client, openai_api):
    openai_api.script = [([], 'failed')]
    assert ask(env, client) == [ERROR]


def test_a_refused_key_is_an_error_message(env, client, openai_api):
    openai_api.script = [401]
    assert ask(env, client) == [ERROR]
    assert len(openai_api.requests) == 1


def test_a_busy_api_is_asked_again(env, client, openai_api):
    openai_api.script = [429, [text('Here now.')]]
    assert ask(env, client) == ['Here now.']


def test_a_stale_model_falls_back_to_the_default(env, monkeypatch):
    """config.json and data/model/ on the server still name Claude models."""
    monkeypatch.setitem(env.tools_cli.config, 'primary_model', 'claude-fable-5-1')
    (env.path / 'data' / 'model').mkdir()
    (env.path / 'data' / 'model' / f'{OWNER}.txt').write_text('claude-fable-5-2')
    assert env.tools_cli.get_model(OWNER) == 'gpt-6.3-astra'
