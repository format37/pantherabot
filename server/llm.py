"""The model call: OpenAI's Responses API, with the bot's tools run in-process.

`answer()` is one attempt at an answer. It sends the prompt, runs the functions
the model calls (bot_tools), hands their results back, and repeats until the
model answers with text. Nothing is kept between answers, here or at OpenAI
(`store=False`): the chat's history travels in the prompt.

Every request of an answer repeats the input so far. OpenAI caches it for 30
minutes, so from the second request on it costs a twentieth of the input price;
the usage line in the log shows it.

Cancelling an answer (an edit, edits.py) closes the connection at once.
"""
import json
import logging
import os

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# Requests in one answer, the last of them without tools: an answer that is
# still calling tools then has to end in text.
MAX_TURNS = 10


def function_tools(tools):
    """bot_tools' tools ({name: Tool}) as the API takes them."""
    return [{
        'type': 'function',
        'name': tool.name,
        'description': tool.description,
        'parameters': tool.schema,
        # Strict mode needs every parameter required, and most tools have
        # optional ones. Left out, the API would try to make it strict.
        'strict': False,
    } for tool in tools.values()]


def tool_output(result):
    """A tool's result ({'content': [text and image blocks]}) as function output."""
    output = []
    for block in result['content']:
        if block['type'] == 'image':
            output.append({
                'type': 'input_image',
                'image_url': f"data:{block['mimeType']};base64,{block['data']}",
                'detail': 'auto',       # GPT-6: the image as it is, not scaled
            })
        else:
            prefix = 'Error: ' if result.get('is_error') else ''
            output.append({'type': 'input_text', 'text': prefix + block['text']})
    return output


async def run_tool(tools, call):
    """Run one function call. Whatever goes wrong is told to the model."""
    try:
        tool = tools[call.name]
        args = json.loads(call.arguments or '{}')
        missing = [name for name in tool.schema.get('required', ()) if name not in args]
        if missing:
            raise ValueError(f'missing {", ".join(missing)}')
        result = await tool.handler(args)
    except Exception as e:
        logger.error(f'Tool {call.name} failed: {type(e).__name__}: {e}', exc_info=True)
        result = {'content': [{'type': 'text', 'text': f'{type(e).__name__}: {e}'}],
                  'is_error': True}
    return tool_output(result)


def message_text(response):
    """The text of a response for the user, without progress notes ("commentary")."""
    parts = []
    for item in response.output:
        if item.type != 'message' or item.phase == 'commentary':
            continue
        for part in item.content:
            parts.append(part.refusal if part.type == 'refusal' else part.text)
    return ''.join(parts).strip()


async def final_response(client, request):
    """The finished response, whether completed, incomplete or failed.

    Streamed, so that the connection is not idle while the model thinks. The
    client's own get_final_response() raises for anything but a completed one,
    and an answer cut off half-way is worth sending.
    """
    async with await client.responses.create(**request, stream=True) as stream:
        async for event in stream:
            if event.type in ('response.completed', 'response.incomplete', 'response.failed'):
                return event.response
    raise RuntimeError('the stream ended without a response')


def log_usage(model, effort, turns, usages):
    """One line per answer with what it is billed for."""
    def total(get):
        return sum(get(u) or 0 for u in usages)

    logger.info(
        f'Usage: {model} effort={effort} requests={turns} '
        f'input={total(lambda u: u.input_tokens)} '
        f'cached={total(lambda u: u.input_tokens_details.cached_tokens)} '
        f'cache_write={total(lambda u: u.input_tokens_details.cache_write_tokens)} '
        f'output={total(lambda u: u.output_tokens)} '
        f'reasoning={total(lambda u: u.output_tokens_details.reasoning_tokens)}')


async def answer(instructions, prompt, model, effort, tools=None):
    """The model's answer to `prompt`. `tools` is what bot_tools.build_tools() returns."""
    tools = tools or {}
    history = [
        # A developer message rather than `instructions`: those are billed
        # uncached on every request (GPT-6.2 and later).
        {'role': 'developer', 'content': instructions},
        {'role': 'user', 'content': prompt},
    ]
    texts, usages = [], []
    turn = 0
    # Reads OPENAI_API_KEY; retries a refused connection, a 429 and a 5xx twice.
    async with AsyncOpenAI() as client:
        try:
            for turn in range(1, MAX_TURNS + 1):
                request = {'model': model, 'input': history, 'store': False,
                           'reasoning': {'effort': effort}}
                if tools:
                    request['tools'] = function_tools(tools)
                    if turn == MAX_TURNS:
                        request['tool_choice'] = 'none'
                response = await final_response(client, request)
                if response.usage:
                    usages.append(response.usage)
                if response.status != 'completed':
                    logger.warning(f'Response {response.status}: '
                                   f'{response.error or response.incomplete_details}')
                if response.error:
                    raise RuntimeError(f'{response.error.code}: {response.error.message}')
                texts.append(message_text(response))
                calls = [item for item in response.output if item.type == 'function_call']
                if not calls or response.status != 'completed':
                    break
                # The reasoning goes back too, encrypted, with the calls it led to.
                history += [item.model_dump(exclude_none=True, by_alias=True)
                            for item in response.output]
                # One after another: the outbox keeps the order of the calls.
                for call in calls:
                    logger.info(f'Tool call: {call.name}')
                    history.append({'type': 'function_call_output', 'call_id': call.call_id,
                                    'output': await run_tool(tools, call)})
        finally:
            log_usage(model, effort, turn, usages)
    return '\n\n'.join(text for text in texts if text)
