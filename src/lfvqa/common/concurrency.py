"""Order-preserving thread-pool fan-out for a stage's independent units.

Every stage in the repo has a unit whose LLM calls don't depend on each other, so
they can all be dispatched at once:

  - script parsing fans out over pages, scenes, characters and coref chunks;
  - belief pass 1 fans out over scenes, pass 2a/2b over the characters *within*
    one scene (sequential between scenes, parallel across characters — the
    per-scene barrier lives in the runner, not here);
  - shot captioning fans out over shots.

Both backends' calls are blocking HTTP, so a thread pool gives real parallelism:
OpenAI runs concurrent requests (bounded by rate limits); a local vLLM Qwen server
continuous-batches them on the GPU. `concurrency=1` reproduces fully sequential
execution.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Sequence, TypeVar

from tqdm import tqdm

T = TypeVar("T")
R = TypeVar("R")


def parallel_map(fn: Callable[[T], R], items: Sequence[T], *,
                 concurrency: int, desc: str = "") -> list[R]:
    """Apply `fn` to each item and return results in INPUT order.

    `concurrency <= 1` runs sequentially; `> 1` fans the calls out across a
    thread pool of that size. A `fn` that raises aborts the run; whatever each
    call already wrote to the cache is kept, so a re-run resumes from there.
    (The belief runners wrap `fn` in their own try/except so one bad character
    never aborts a whole film — see `passes.py`.)
    """
    items = list(items)
    if concurrency <= 1:
        return [fn(x) for x in tqdm(items, desc=desc, disable=not desc, unit="call")]

    results: list[R] = [None] * len(items)  # type: ignore[list-item]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        fut_to_idx = {pool.submit(fn, x): i for i, x in enumerate(items)}
        for fut in tqdm(as_completed(fut_to_idx), total=len(items),
                        desc=desc, disable=not desc, unit="call"):
            results[fut_to_idx[fut]] = fut.result()
    return results
