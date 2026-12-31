"""A stand-in for api.openai.com: just enough of POST /v1/responses for the real client.

Each request takes the next item of `script`:
  a list         the output items of a completed response
  (list, status) the same, ending as 'incomplete' or 'failed'
  'hang'         a stream that starts and never ends, until the client hangs up
  an int         an HTTP error with that status
With the script used up, it answers 'hello from the fake API'.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def text(value, phase=None):
    return {'type': 'message', 'id': 'msg_1', 'role': 'assistant', 'status': 'completed',
            'phase': phase, 'content': [{'type': 'output_text', 'text': value, 'annotations': []}]}


def call(name, arguments, call_id='call_1'):
    return {'type': 'function_call', 'id': 'fc_' + call_id, 'call_id': call_id, 'name': name,
            'arguments': arguments if isinstance(arguments, str) else json.dumps(arguments),
            'status': 'completed'}


def reasoning():
    return {'type': 'reasoning', 'id': 'rs_1', 'summary': [], 'encrypted_content': 'SEALED'}


class FakeOpenAI:
    def __init__(self, script=()):
        self.script = list(script)
        self.requests = []
        self.hung_up = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                outer.requests.append(body)
                step = outer.script.pop(0) if outer.script else [text('hello from the fake API')]
                if isinstance(step, int):
                    data = json.dumps({'error': {'message': 'refused', 'code': 'x'}}).encode()
                    self.send_response(step)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                output, status = step if isinstance(step, tuple) else (step, 'completed')
                self.event('created', outer.response(body, [], 'in_progress'))
                if step == 'hang':
                    try:
                        for _ in range(1500):
                            self.event('in_progress', outer.response(body, [], 'in_progress'))
                            time.sleep(0.02)
                    except OSError:
                        outer.hung_up.set()
                    return
                self.event(status, outer.response(body, output, status))

            def event(self, kind, response):
                event = {'type': f'response.{kind}', 'sequence_number': 0, 'response': response}
                self.wfile.write(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n'.encode())
                self.wfile.flush()

        self.http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.http.daemon_threads = True
        self.url = f'http://127.0.0.1:{self.http.server_port}/v1'
        threading.Thread(target=self.http.serve_forever, kwargs={'poll_interval': 0.05},
                         daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()

    @staticmethod
    def response(body, output, status):
        return {
            'id': 'resp_1', 'object': 'response', 'created_at': 0, 'model': body['model'],
            'status': status, 'output': output, 'tools': [], 'tool_choice': 'auto',
            'parallel_tool_calls': True,
            'error': {'code': 'server_error', 'message': 'it broke'} if status == 'failed' else None,
            'incomplete_details': {'reason': 'max_output_tokens'} if status == 'incomplete' else None,
            'usage': {'input_tokens': 100, 'output_tokens': 20, 'total_tokens': 120,
                      'input_tokens_details': {'cached_tokens': 60, 'cache_write_tokens': 40},
                      'output_tokens_details': {'reasoning_tokens': 15}},
        }
