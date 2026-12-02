from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from mendset.requests import RequestQueue


def test_two_clients_share_dp_step_and_stop_independently():
    class Engine:
        width = 2
        active = [(0, 0), (0, 1)]
        identities = {m: {"dp": True} for m in active}

        def stream(self, prompts, budget):
            assert sorted(prompts) == [[10], [20]]
            for step in range(budget):
                yield [row[0] + step for row in prompts]

    queue = RequestQueue(Engine())
    ready = Barrier(2)

    def request(value):
        ready.wait()
        return list(queue.stream([value], 3, stop_ids={11}))

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(request, [10, 20])) == [[10, 11], [20, 21, 22]]
    finally:
        queue.close()


def test_request_error_reaches_client_and_queue_continues():
    import pytest

    class Engine:
        width = 1
        active = [(0, 0)]
        identities = {(0, 0): {"dp": False}}

        def stream(self, prompt, budget):
            if prompt == [1]:
                raise ValueError("invalid request")
            yield from range(budget)

    queue = RequestQueue(Engine())
    try:
        with pytest.raises(ValueError, match="invalid request"):
            list(queue.stream([1], 1))
        assert list(queue.stream([2], 2)) == [0, 1]
    finally:
        queue.close()
