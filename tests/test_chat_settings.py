"""Model and effort per chat: set by tools, read by every later answer and by /reset."""
import asyncio

from conftest import ALICE, OWNER, message


def set_effort(env, chat_id, effort):
    tools = env.bot_tools.build_tools(chat_id, 1, [])
    return asyncio.run(tools['set_effort'].handler({'effort': effort}))


def set_model(env, chat_id, model):
    tools = env.bot_tools.build_tools(chat_id, 1, [])
    return asyncio.run(tools['set_model'].handler({'model': model}))


def test_the_tool_sets_this_chat_only(env):
    assert env.tools_cli.get_effort(ALICE) == 'high'
    result = set_effort(env, ALICE, 'max')
    text = result['content'][0]['text']
    assert 'Effort in this chat: max (was high)' in text
    assert f'Model: {env.tools_cli.primary_model()}.' in text
    assert env.tools_cli.get_effort(ALICE) == 'max'
    assert env.tools_cli.get_effort(OWNER) == 'high'
    prompt = env.server.panthera.get_system_prompt(str(ALICE))
    assert 'at effort max.' in prompt


def test_an_unknown_level_is_refused(env):
    assert set_effort(env, ALICE, 'ultra')['is_error']
    assert env.tools_cli.get_effort(ALICE) == 'high'


def test_the_model_is_switched_in_this_chat_only(env):
    default = env.tools_cli.primary_model()
    assert env.tools_cli.get_model(ALICE) == default
    set_effort(env, ALICE, 'low')
    text = set_model(env, ALICE, 'gpt-6-luna')['content'][0]['text']
    assert text == (f'Model in this chat: gpt-6-luna (was {default}), from the next '
                    f'message on; this reply still runs on {default}. Effort: low.')
    assert env.tools_cli.get_model(ALICE) == 'gpt-6-luna'
    assert env.tools_cli.get_model(OWNER) == default
    prompt = env.server.panthera.get_system_prompt(str(ALICE))
    assert 'you run on gpt-6-luna at effort low.' in prompt


def test_an_unknown_model_is_refused(env):
    assert set_model(env, ALICE, 'gpt-4o')['is_error']
    assert env.tools_cli.get_model(ALICE) == env.tools_cli.primary_model()


def test_reset_names_the_bot_model_and_effort(env, client, monkeypatch):
    monkeypatch.setenv('BOT_USERNAME', 'janet_bot')
    set_effort(env, ALICE, 'low')
    set_model(env, ALICE, 'gpt-6.2-sol')
    body = client.raw.post('/message', json=message(ALICE, 5, '/reset')).json()['body']
    assert body == ('Chat messages memory has been cleaned.\n'
                    'Bot: Janet (@janet_bot)\n'
                    'Model: gpt-6.2-sol\n'
                    'Effort: low')
    # Both outlive /reset, as the memory and the custom prompt do.
    assert env.tools_cli.get_effort(ALICE) == 'low'
    assert env.tools_cli.get_model(ALICE) == 'gpt-6.2-sol'


def test_the_api_gets_the_chats_model_and_effort(env, client, openai_api):
    set_effort(env, ALICE, 'xhigh')
    set_model(env, ALICE, 'gpt-6.2-sol')
    client.post('/message', json=message(ALICE, 10, 'think hard'))
    request, = openai_api.requests
    assert request['model'] == 'gpt-6.2-sol' and request['reasoning'] == {'effort': 'xhigh'}


def test_help_lists_the_models_and_efforts(env, client):
    set_model(env, ALICE, 'gpt-6.2-sol')
    client.raw.post('/message', json=message(ALICE, 6, '/help'))
    text = [e['text'] for e in env.events if e['kind'] == 'message'][-1]
    # MarkdownV2: every - . ( ) outside markup is escaped.
    assert '*Model & Effort*\n• This chat: gpt\\-6\\.2\\-sol, effort high\n' in text
    for model in env.tools_cli.MODELS:
        assert model.replace('-', '\\-').replace('.', '\\.') in text
    assert 'GPT\\-6\\.2 Sol: for everyday tasks' in text
    assert 'low, medium, high, xhigh, max \\(default high\\)' in text
