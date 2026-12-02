from http.server import HTTPServer
from threading import Thread

from harness.drill.rank_memory.benchmark import measure
from mendset.serve import handler_for


def test_source_streaming_client():
    class Engine:
        def stream(self, prompt, budget):
            assert prompt == [1, 2]
            yield from range(budget)

    with HTTPServer(("127.0.0.1", 0), handler_for(Engine(), 32)) as server:
        thread = Thread(target=server.handle_request)
        thread.start()
        result = measure(f"http://127.0.0.1:{server.server_port}", [1, 2], 12)
        thread.join(3)
        assert result["tokens"] == 12 and len(result["arrivals"]) == 12


def test_text_response_with_stop_token():
    import requests

    class Tokenizer:
        eos_token_id = 9

        def encode(self, text):
            assert text == "Name one planet."
            return [3]

        def decode(self, ids, skip_special_tokens):
            assert skip_special_tokens and ids == [4, 9]
            return "Mars"

    class Engine:
        def stream(self, prompt, budget, stop_ids):
            assert prompt == [3] and budget == 8 and stop_ids == {9}
            yield from [4, 9]

    with HTTPServer(
        ("127.0.0.1", 0), handler_for(Engine(), 32, tokenizer=Tokenizer())
    ) as server:
        thread = Thread(target=server.handle_request)
        thread.start()
        answer = requests.post(
            f"http://127.0.0.1:{server.server_port}/generate",
            json={
                "text": "Name one planet.",
                "sampling_params": {"max_new_tokens": 8, "temperature": 0},
            },
            timeout=5,
        )
        thread.join(3)
        assert answer.json() == {
            "output_ids": [4, 9],
            "text": "Mars",
            "meta_info": {"prompt_tokens": 1, "completion_tokens": 2},
        }
