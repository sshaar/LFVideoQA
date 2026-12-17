"""Pass V — optional semantic grounding verification of meta-beliefs.

The parse-time grounding gate (`qwen_parsers.is_grounded`) drops meta-beliefs whose
basis doesn't RESOLVE to real event ids. Pass V is the semantic complement: it asks
the model whether the cited (real) events actually SUPPORT each meta-belief, and
drops the ones they don't — keeping fabricated-but-grounded claims out of training
data. Verification has no cross-scene dependency, so it runs fully parallel over
(character, scene). Optional (`--verify`); writes a verified copy + a rejects log and
leaves the original `meta_beliefs.json` intact.
"""

from __future__ import annotations

from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger
from .schemas import CanonicalTimeline, MetaBeliefTimeline, MetaBeliefUpdate

log = get_logger("passV.verify")


def run_verify(canonical: CanonicalTimeline,
               meta: dict[str, MetaBeliefTimeline], backend,
               concurrency: int = 1) -> tuple[dict[str, MetaBeliefTimeline], list[dict]]:
    """Return (verified_timelines, rejects). Each (character, scene) with meta-beliefs
    is audited concurrently; unsupported items are removed and logged."""
    scenes_by_id = {s.scene_id: s for s in canonical.scenes}
    units = [(c, upd) for c, tl in meta.items()
             for upd in tl.updates if upd.new_or_changed]
    log.info("Pass V: auditing %d (character, scene) meta-belief sets (concurrency=%d)",
             len(units), concurrency)

    def work(unit):
        c, upd = unit
        sc = scenes_by_id.get(upd.scene_id)
        if sc is None:  # no canonical scene -> can't verify; keep as-is
            return c, upd.scene_id, list(upd.new_or_changed), []
        try:
            keep_map = backend.verify_meta_beliefs(
                film_title=canonical.film_title, character=c,
                scene_canonical=sc, items=upd.new_or_changed)
        except Exception as e:  # noqa: BLE001 — verification failure keeps items
            log.error("verify FAILED for %s %s: %s: %s", c, upd.scene_id,
                      type(e).__name__, e)
            return c, upd.scene_id, list(upd.new_or_changed), []
        kept, rejected = [], []
        for i, m in enumerate(upd.new_or_changed, 1):
            (kept if keep_map.get(i, True) else rejected).append(m)
        return c, upd.scene_id, kept, rejected

    results = parallel_map(work, units, concurrency=concurrency, desc="passV")
    kept_by = {(c, sid): kept for (c, sid, kept, _rej) in results}
    rejects = [{"character": c, "scene_id": sid, **m.model_dump()}
               for (c, sid, _kept, rej) in results for m in rej]

    verified: dict[str, MetaBeliefTimeline] = {}
    for c, tl in meta.items():
        updates = []
        for upd in tl.updates:
            items = kept_by.get((c, upd.scene_id), list(upd.new_or_changed)) \
                if upd.new_or_changed else []
            updates.append(MetaBeliefUpdate(scene_id=upd.scene_id, new_or_changed=items))
        verified[c] = MetaBeliefTimeline(character_id=c, target_set=tl.target_set,
                                         updates=updates)
    log.info("Pass V: dropped %d unsupported meta-belief(s) of %d audited",
             len(rejects), sum(len(u.new_or_changed) for _, u in units))
    return verified, rejects
