"""Serialize engine ownership and batch compatible HTTP clients across DP ranks."""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import os
from queue import Queue
from threading import Condition, Thread
import time


@dataclass
class Generation:
    prompt: list
    budget: int
    options: dict
    tokens: Queue = field(default_factory=Queue)
    done: Future = field(default_factory=Future)


class RequestQueue:
    def __init__(self, service):
        self.service = service
        self.pending = deque()
        self.cv = Condition()
        self.closed = False
        self.worker = Thread(target=self.run)
        self.worker.start()

    def stream(self, prompt, budget, **options):
        call = Generation(prompt, budget, options)
        with self.cv:
            if self.closed:
                raise RuntimeError("inference service is closing")
            self.pending.append(call)
            self.cv.notify()
        while (token := call.tokens.get()) is not None:
            yield token
        call.done.result()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.worker.join()

    def run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                first = self.pending.popleft()
                batch = [first]
                dp = all(
                    self.service.identities[m].get("dp") for m in self.service.active
                )
                if (
                    dp
                    and not isinstance(first.prompt[0], list)
                    and self.service.width > 1
                ):
                    chunk = int(os.environ.get("MENDSET_PREFILL_CHUNK", "2048"))
                    window = (len(first.prompt) - 1) // chunk
                    deadline = time.monotonic() + 0.005
                    while len(batch) < self.service.width:
                        match = next(
                            (
                                c
                                for c in self.pending
                                if not isinstance(c.prompt[0], list)
                                and c.budget == first.budget
                                and (len(c.prompt) - 1) // chunk == window
                                and c.options == first.options
                            ),
                            None,
                        )
                        if match is not None:
                            self.pending.remove(match)
                            batch.append(match)
                            continue
                        delay = deadline - time.monotonic()
                        if self.closed or delay <= 0:
                            break
                        self.cv.wait(delay)
            try:
                if len(batch) == 1:
                    for token in self.service.stream(
                        first.prompt, first.budget, **first.options
                    ):
                        first.tokens.put(token)
                else:
                    options = first.options.copy()
                    stop = options.pop("stop_ids", ())
                    prompts = [c.prompt for c in batch]
                    prompts.extend([first.prompt] * (self.service.width - len(batch)))
                    for column in self.service.stream(prompts, first.budget, **options):
                        for call, token in zip(batch, column):
                            if not call.done.done():
                                call.tokens.put(token)
                                if token in stop:
                                    call.done.set_result(None)
                                    call.tokens.put(None)
                for call in batch:
                    if not call.done.done():
                        call.done.set_result(None)
                        call.tokens.put(None)
            except Exception as exc:
                for call in batch:
                    if not call.done.done():
                        call.done.set_exception(exc)
                        call.tokens.put(None)
