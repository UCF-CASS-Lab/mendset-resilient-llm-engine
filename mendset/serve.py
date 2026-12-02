"""Token-ID generation with the Mendset cumulative SSE wire format."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .service import Service


def handler_for(service, context, options=dict, tokenizer=None, stream_fn=None):
    stream_fn = stream_fn or service.stream

    def get_tokenizer():
        nonlocal tokenizer
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(service.model, local_files_only=True)
        return tokenizer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ready\n")

        def do_POST(self):
            if self.path != "/generate":
                self.send_error(404)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 16 * 1024 * 1024:
                    raise ValueError("invalid body size")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
                params = body.get("sampling_params", body)
                if not isinstance(params, dict):
                    raise ValueError("sampling_params must be an object")
                budget = params["max_new_tokens"]
                text_input = "text" in body
                if text_input:
                    if not isinstance(body["text"], str) or "input_ids" in body:
                        raise ValueError("supply one text string or input_ids")
                    prompt = get_tokenizer().encode(body["text"])
                else:
                    prompt = body["input_ids"]
                multiple = (
                    isinstance(prompt, list)
                    and bool(prompt)
                    and isinstance(prompt[0], list)
                )
                prompts = prompt if multiple else [prompt]
                if (
                    type(budget) is not int
                    or budget < 1
                    or any(
                        not isinstance(row, list)
                        or not row
                        or any(type(t) is not int or t < 0 for t in row)
                        or len(row) + budget > context
                        for row in prompts
                    )
                ):
                    raise ValueError("invalid input_ids or max_new_tokens")
                if multiple:
                    from os import environ

                    chunk = int(environ.get("MENDSET_PREFILL_CHUNK", "2048"))
                    if (
                        not all(service.identities[m].get("dp") for m in service.active)
                        or len(prompt) != service.width
                        or not params.get("ignore_eos")
                        or len({(len(row) - 1) // chunk for row in prompt}) != 1
                    ):
                        raise ValueError(
                            "batched token IDs require one prompt per DP rank finishing prefill in the same step and ignore_eos=true"
                        )
            except (TypeError, KeyError, ValueError) as err:
                self.send_error(400, str(err))
                return
            stream = body.get("stream", False)
            if params.get("temperature", 0) != 0:
                self.send_error(400, "protected generation supports greedy decoding")
                return
            generation = options()
            if not params.get("ignore_eos", False):
                eos = get_tokenizer().eos_token_id
                if eos is not None:
                    generation["stop_ids"] = {eos}

            def headers():
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "text/event-stream" if stream else "application/json",
                )
                self.end_headers()

            if stream:
                headers()
            detached = False
            ids = [[] for _ in prompts] if multiple else []

            def payload():
                row = dict(
                    output_ids=ids,
                    meta_info=dict(
                        prompt_tokens=[len(r) for r in prompts]
                        if multiple
                        else len(prompt),
                        completion_tokens=[len(r) for r in ids]
                        if multiple
                        else len(ids),
                    ),
                )
                if text_input:
                    row["text"] = get_tokenizer().decode(ids, skip_special_tokens=True)
                return json.dumps(row).encode()

            try:
                for token in stream_fn(prompt, budget, **generation):
                    if multiple:
                        for row, value in zip(ids, token, strict=True):
                            row.append(value)
                    else:
                        ids.append(token)
                    if stream and not detached:
                        try:
                            self.wfile.write(b"data: " + payload() + b"\n\n")
                            self.wfile.flush()
                        except OSError:
                            detached = True
            except (RuntimeError, TimeoutError, ValueError) as exc:
                self.log_error("generation failed: %s", exc)
                if not stream:
                    self.send_error(503, "inference failed before completion")
                elif not detached:
                    self.wfile.write(
                        b'event: error\ndata: {"error":"inference failed before completion"}\n\n'
                    )
                return
            if not detached:
                if stream:
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    headers()
                    self.wfile.write(payload())

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("model")
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--groups", type=int, choices=(1, 2), default=2)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--context", type=int, default=512)
    a = p.parse_args()
    service = Service(a.directory, a.width, a.groups, a.model, a.context)

    from .requests import RequestQueue

    queue = RequestQueue(service)
    try:
        with ThreadingHTTPServer(
            (a.host, a.port), handler_for(service, a.context, stream_fn=queue.stream)
        ) as server:
            server.serve_forever()
    finally:
        queue.close()
        service.close()


if __name__ == "__main__":
    main()
