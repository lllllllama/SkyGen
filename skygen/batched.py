"""Step synchronous simulator batches from independent blocking expert policies."""
from queue import Queue
from threading import Thread


class _Cancelled(Exception):
    pass


class _Channel:
    def __init__(self, initial):
        self.requests = Queue()
        self.responses = Queue()
        self.observation = initial

    def _request(self, kind, data):
        self.requests.put((kind, data))
        value = self.responses.get()
        if isinstance(value, _Cancelled):
            raise value
        return value

    def read(self, query):
        """Fetch task state on the simulator thread without advancing time."""
        return self._request("read", query)

    def step(self, action):
        self.observation = self._request("step", action)
        return self.observation

    def run(self, policy, index):
        try:
            self.requests.put(("done", policy(index, self)))
        except _Cancelled:
            pass
        except BaseException as error:
            self.requests.put(("error", error))


def rollout(initial, policy, advance, read, *, timeout=120):
    """Return results by slot. A finished policy never receives another action.

    initial maps slot ids to observations. advance takes {slot: action} and returns
    the corresponding observations. Only the calling thread runs advance and read.
    Policies should return a result for an expected task failure. Unexpected errors
    abort the batch and wake policies blocked on simulator requests.
    """
    if not initial or timeout <= 0:
        raise ValueError("Expected a nonempty batch and a positive timeout")
    slots = {i: _Channel(obs) for i, obs in initial.items()}
    threads = [Thread(target=c.run, args=(policy, i), daemon=True)
               for i, c in slots.items()]
    results = {}
    try:
        for thread in threads:
            thread.start()
        while slots:
            actions = {}
            for index, channel in list(slots.items()):
                while True:
                    kind, data = channel.requests.get(timeout=timeout)
                    if kind == "read":
                        channel.responses.put(read(index, data))
                        continue
                    if kind == "error":
                        raise data
                    if kind == "done":
                        results[index] = data
                        del slots[index]
                    else:
                        actions[index] = data
                    break
            if actions:
                obs = advance(actions)
                if obs.keys() != actions.keys():
                    raise ValueError("Observation slots do not match the active policies")
                for index in actions:
                    slots[index].responses.put(obs[index])
        return results
    finally:
        for channel in slots.values():
            channel.responses.put(_Cancelled())
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=1)
