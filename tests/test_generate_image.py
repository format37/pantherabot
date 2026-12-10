"""generate_image: Nano Banana 3 at 2K, every image of the answer, refusals before the call.

A fake genai client (conftest.FakeGemini) answers with real google.genai
response objects; nothing reaches the network.
"""
import asyncio

import pytest

from conftest import ALICE, FakeGemini, gemini_response

PNG = b'\x89PNG\r\n\x1a\n one'
PNG2 = b'\x89PNG\r\n\x1a\n two'
JPEG = b'\xff\xd8\xff\xe0 three'


def put(env, name, data=b'\xff\xd8\xff\xe0 photo', chat_id=ALICE):
    folder = env.work / str(chat_id)
    folder.mkdir(exist_ok=True)
    (folder / name).write_bytes(data)
    return name


def draw(env, args, outbox=None, chat_id=ALICE):
    """Call the tool as the model would; returns (result text, is_error, outbox)."""
    outbox = [] if outbox is None else outbox
    tools = env.bot_tools.build_tools(chat_id, 1, outbox)
    result = asyncio.run(tools['generate_image'].handler(args))
    return result['content'][0]['text'], bool(result.get('is_error')), outbox


def image_config(request):
    return request.config.image_config


def test_the_request_is_2k_with_no_ratio_unless_asked(env, monkeypatch):
    gemini = FakeGemini(gemini_response(JPEG), gemini_response(JPEG)).install(env, monkeypatch)
    put(env, 'cat.jpg')
    put(env, 'hat.png', PNG)

    draw(env, {'prompt': 'the cat from image 1 in the hat from image 2',
               'file_list': ['cat.jpg', 'hat.png']})
    draw(env, {'prompt': 'a banner', 'aspect_ratio': '21:9'})

    first, second = gemini.requests
    assert first.model == 'fake-image-model'
    assert image_config(first).image_size == '2K'
    assert image_config(first).aspect_ratio is None
    assert image_config(first).background is None and image_config(first).task is None
    assert first.config.response_modalities == ['IMAGE', 'TEXT']
    parts = first.contents[0].parts
    assert [(p.inline_data.mime_type, p.inline_data.data) for p in parts[:2]] == [
        ('image/jpeg', b'\xff\xd8\xff\xe0 photo'), ('image/png', PNG)]
    assert parts[2].text == 'the cat from image 1 in the hat from image 2'

    assert image_config(second).image_size == '2K'
    assert image_config(second).aspect_ratio == '21:9'
    assert len(second.contents[0].parts) == 1


def test_every_image_reaches_the_outbox_in_order_and_thoughts_do_not(env, monkeypatch):
    FakeGemini(gemini_response(PNG, ('image/jpeg', JPEG), PNG2, text='Two cats and a dog.',
                               thoughts=[b'\x89PNG draft'], empty_parts=2)).install(env, monkeypatch)
    text, is_error, outbox = draw(env, {'prompt': 'three pets'})

    assert not is_error
    assert text == '3 images generated. They will be sent to the chat with your reply.'
    assert [(o.kind, o.data, o.filename) for o in outbox] == [
        ('photo', PNG, 'image-1.png'), ('photo', JPEG, 'image-2.jpg'), ('photo', PNG2, 'image-3.png')]
    assert outbox[0].caption == '||Two cats and a dog\\.||'
    assert [o.caption for o in outbox[1:]] == [None, None]
    assert all(o.cache_inline and o.parse_mode == 'MarkdownV2' for o in outbox)


def test_one_image_reads_as_before(env, monkeypatch):
    FakeGemini(gemini_response(JPEG)).install(env, monkeypatch)
    text, is_error, outbox = draw(env, {'prompt': 'a cat'})
    assert (text, is_error) == ('Image generated. It will be sent to the chat with your reply.', False)
    assert [(o.kind, o.filename, o.caption) for o in outbox] == [('photo', 'image.jpg', '||a cat||')]


@pytest.mark.parametrize('response, expected', [
    (gemini_response(finish_reason='IMAGE_SAFETY'), 'the model stopped with IMAGE_SAFETY'),
    (gemini_response(PNG, finish_reason='MAX_TOKENS'), 'the model stopped with MAX_TOKENS'),
    (gemini_response(text='I cannot draw that.'), 'No image data returned; the model said: I cannot draw that.'),
])
def test_an_answer_that_did_not_finish_is_an_error_that_names_why(env, monkeypatch, response, expected):
    FakeGemini(response).install(env, monkeypatch)
    text, _, outbox = draw(env, {'prompt': 'a cat'})
    assert text == f'Image generation failed: {expected}'
    assert outbox == []


def test_a_blocked_prompt_names_the_block(env, monkeypatch):
    from google.genai import types
    blocked = types.GenerateContentResponse(prompt_feedback=types.GenerateContentResponsePromptFeedback(
        block_reason='PROHIBITED_CONTENT', block_reason_message='not allowed'))
    FakeGemini(blocked).install(env, monkeypatch)
    text, _, outbox = draw(env, {'prompt': 'something'})
    assert text == 'Image generation failed: the request was blocked (PROHIBITED_CONTENT): not allowed'
    assert outbox == []


@pytest.mark.parametrize('files, data, expected', [
    ([f'p{i}.jpg' for i in range(15)], None, '15 input images: the image model takes at most 14.'),
    (['logo.svg'], b'<svg xmlns="http://www.w3.org/2000/svg"/>', 'is an SVG'),
    (['logo.png'], b'\xef\xbb\xbf<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"/>', 'is an SVG'),
])
def test_what_the_model_cannot_read_is_refused_before_the_call(env, monkeypatch, files, data, expected):
    gemini = FakeGemini().install(env, monkeypatch)
    for name in files:
        put(env, name, data or b'\xff\xd8\xff\xe0 photo')
    text, is_error, outbox = draw(env, {'prompt': 'use these', 'file_list': files})
    assert is_error and expected in text
    if 'SVG' in expected:
        assert 'Convert it to PNG in the sandbox' in text
    assert gemini.requests == [] and outbox == []


def test_a_ratio_the_api_does_not_take_is_refused_before_the_call(env, monkeypatch):
    gemini = FakeGemini().install(env, monkeypatch)
    text, is_error, _ = draw(env, {'prompt': 'a banner', 'aspect_ratio': '2:1'})
    assert is_error and "aspect_ratio '2:1' is not one of" in text
    assert gemini.requests == []


def test_a_png_too_big_for_a_photo_is_sent_as_a_jpeg(env, monkeypatch):
    import io

    from PIL import Image
    noise = Image.effect_noise((2400, 1800), 60).convert('RGB')
    buf = io.BytesIO()
    noise.save(buf, 'PNG')
    big = buf.getvalue()
    assert len(big) > env.tools_cli.TELEGRAM_PHOTO_MAX_BYTES
    FakeGemini(gemini_response(big)).install(env, monkeypatch)
    _, _, outbox = draw(env, {'prompt': 'static'})
    assert outbox[0].filename == 'image.jpg' and outbox[0].data[:3] == b'\xff\xd8\xff'
    assert len(outbox[0].data) <= env.tools_cli.TELEGRAM_PHOTO_MAX_BYTES
