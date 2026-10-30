#!/usr/bin/env python3
"""Deterministic protocol mock for SQL AI function regression tests."""
import argparse
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def embedding(text, dimension):
    value = int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:4], 'big')
    return [value] + [float((value + i) % 97) / 97 for i in range(1, dimension)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--events', type=Path, required=True)
    args = parser.parse_args()
    args.events.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_):
            pass

        def reply(self, status, value):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
                with lock, args.events.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'path': self.path, 'body': request}, ensure_ascii=False) + '\n')
                if self.path.endswith('/chat/completions'):
                    messages = request['messages']
                    content = messages[-1]['content']
                    assert isinstance(content, str)
                    self.reply(200, {'choices': [{'message': {'role': 'assistant', 'content': 'mock:' + content}}]})
                elif self.path.endswith('/api/generate'):
                    assert request.get('stream') is False
                    content = request['prompt']
                    assert isinstance(content, str)
                    self.reply(200, {'response': 'mock:' + content, 'done': True})
                elif self.path.endswith('/embeddings') or self.path.endswith('/api/embed'):
                    inputs = request['input']
                    assert isinstance(inputs, list) and inputs and all(isinstance(x, str) for x in inputs)
                    dimension = request.get('dimensions', 768)
                    assert type(dimension) is int and 0 < dimension <= 4096
                    vectors = [embedding(text, dimension) for text in inputs]
                    if '/api/embed' in self.path:
                        response = {'embeddings': vectors}
                    else:
                        data = [{'index': i, 'embedding': vector} for i, vector in enumerate(vectors)]
                        data.reverse()
                        if '/invalid-duplicate/' in self.path and len(data) > 1:
                            data[0]['index'] = data[1]['index']
                        elif '/invalid-dimension/' in self.path:
                            data[0]['embedding'].pop()
                        elif '/invalid-element/' in self.path:
                            data[0]['embedding'][0] = 'not a number'
                        response = {'data': data}
                    self.reply(200, response)
                elif self.path.endswith('/rerank'):
                    documents = request['documents']
                    query = request['query']
                    assert isinstance(documents, list) and documents
                    assert all(isinstance(x, str) for x in documents)
                    results = [{'index': i, 'relevance_score': float(text.casefold().count(query.casefold()))}
                               for i, text in enumerate(documents)]
                    results.reverse()
                    self.reply(200, {'results': results})
                else:
                    self.reply(404, {'error': 'unknown test endpoint'})
            except (ValueError, KeyError, TypeError, AssertionError) as error:
                self.reply(400, {'error': type(error).__name__})

    server = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
    print('AI function protocol mock ready', args.port, flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
