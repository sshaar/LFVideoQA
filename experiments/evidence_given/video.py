"""Setting C, cited_scenes_video: the video of the evidence scenes, with their subtitles.

    python experiments/evidence_given/video.py build  [--smoke] [--workers 16]
    python experiments/evidence_given/video.py answer --model qwen3.6-35b-a3b \
        --base-url http://127.0.0.1:PORT/v1 [--smoke]

Same pipeline as the "Video w/o audio + subtitles" rows (filmqa arm
``film.0.2fps.288p.evs00.srt.<model>``): same reel, same server and serve flags
(run_video.sbatch takes them from filmqa's own ``--print-serve-plan``), same
message layout (video first, subtitle block, then the question), same decoding
(GenerationParams.instruct, temperature 0.3, max_tokens 1024, strip_thinking).
What changes is the video and the subtitles:

* **Video.** The film's existing 0.2 fps / 288p reel, cut to the frames that
  fall inside the question's evidence scenes (``script_gate.scenes``, the same
  scenes as settings A and B), in film order, concatenated into one clip at
  0.2 fps. Scene windows are the alignment index's ``t_start``/``t_end`` (the
  windows Table 1's span is computed from). Reel frame n is the film at 5n s, so
  a scene contributes every reel frame with t_start <= 5n < t_end. A scene
  shorter than one frame step that holds no frame contributes the one reel frame
  nearest its midpoint (counted and reported). Nothing marks scene boundaries.
* **Subtitles.** The cues whose start lies inside an evidence-scene window, in
  order, with their timecodes moved onto the clip's own timeline so they line up
  with the frames the model sees (the whole-film arm's film timecodes line up
  with its reel the same way).
* **Prompt.** One phrase in the system prompt and one in the subtitle header
  name the context (see PROMPT_DIFF).

Clips are written under data/filmreel/_evidence_given/ (scratch), never over a reel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence as E                                        # noqa: E402

from lfvqa import paths                                       # noqa: E402
from lfvqa.baselines import models                            # noqa: E402
from lfvqa.baselines.filmqa import prompts as FP              # noqa: E402
from lfvqa.baselines.filmqa import reel as R                  # noqa: E402
from lfvqa.common.cache import get_cached_response, save_to_cache  # noqa: E402
from lfvqa.common.concurrency import parallel_map             # noqa: E402
from lfvqa.common.logging import get_logger, setup_logging    # noqa: E402

log = get_logger(__name__)

SETTING = "cited_scenes_video"
SPEC = R.ReelSpec(fps=0.2, height=288)
STEP = 1.0 / SPEC.fps                       # 5 s between reel frames
CLIP_ROOT = paths.FILMREEL_DIR / "_evidence_given" / f"cited.{SPEC.id}"
CACHE_NS = "evidence-given-video-v1"
FFMPEG = os.environ.get("FFMPEG") or "ffmpeg"

#: The published system prompt (filmqa.prompts.SYSTEM) and subtitle header, with
#: only the phrase that names the context changed.
SYSTEM = FP.SYSTEM.replace(
    "You are watching a complete feature film.",
    "You are watching a selection of scenes from a feature film, in film order.")
SUBTITLE_HEADER = FP.SUBTITLE_HEADER.replace(
    "The film's subtitles follow, with timecodes.",
    "The subtitles of these scenes follow, with timecodes.")
assert SYSTEM != FP.SYSTEM and SUBTITLE_HEADER != FP.SUBTITLE_HEADER
PROMPT_DIFF = {
    "system": ["You are watching a complete feature film.",
               "You are watching a selection of scenes from a feature film, in film order."],
    "subtitle_header": ["The film's subtitles follow, with timecodes.",
                        "The subtitles of these scenes follow, with timecodes."],
}


# --------------------------------------------------------------------------- #
# plan: which reel frames, which cues
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _index(film: str):
    from lfvqa.baselines.captions import identity as ident
    cues, scenes = ident._load(film)
    return cues, {s["scene_id"]: s for s in scenes}


@lru_cache(maxsize=None)
def reel_frames(film: str) -> int:
    """Frame count of the film's reel (exact decode count, cached)."""
    return R.probe(R.reel_path(film, SPEC)).n_frames


def has_video(film: str) -> bool:
    return R.reel_path(film, SPEC).exists()


def plan(rec: dict) -> dict:
    """Frames and remapped subtitle cues for one question."""
    film = rec["film_id"]
    cues, scenes = _index(film)
    n_total = reel_frames(film)
    ev = sorted(E.evidence_scenes(rec), key=lambda s: scenes[s]["scene_number"])
    frames: List[int] = []
    parts, fallback = [], 0
    for sid in ev:
        ts, te = float(scenes[sid]["t_start"]), float(scenes[sid]["t_end"])
        idx = [n for n in range(int(math.ceil(ts / STEP)), int(math.ceil(te / STEP)))
               if ts <= n * STEP < te and n < n_total]
        fb = False
        if not idx:
            idx = [min(max(int(round((ts + te) / 2 / STEP)), 0), n_total - 1)]
            fb = True
            fallback += 1
        idx = [n for n in idx if n not in frames]      # a fallback frame may repeat a neighbour's
        parts.append({"scene_id": sid, "t_start": ts, "t_end": te, "clip_offset": len(frames),
                      "frames": idx, "fallback": fb})
        frames += idx
    subs = []
    for p in parts:
        if not p["frames"]:
            continue
        first_t = p["frames"][0] * STEP
        lo, hi = p["clip_offset"] * STEP, (p["clip_offset"] + len(p["frames"])) * STEP
        for c in cues:
            t = float(c.get("t", 0.0))
            text = (c.get("text") or "").strip()
            if text and p["t_start"] <= t < p["t_end"]:
                ct = min(max(lo + (t - first_t), lo), hi - 0.001)
                subs.append((ct, text))
    subs.sort(key=lambda x: x[0])
    return {"frames": frames, "parts": parts, "n_fallback_scenes": fallback,
            "subs": subs}


def subtitle_block(subs: List[Tuple[float, str]]) -> str:
    """As filmqa.run.subtitle_block renders cues: ``[hh:mm:ss] text`` per line."""
    from lfvqa.baselines.textqa.transcript import timecode
    return "\n".join(f"[{timecode(t)}] {text}" for t, text in subs)


def clip_path(rec: dict, frames: List[int]) -> Path:
    h = hashlib.sha1(json.dumps(frames).encode()).hexdigest()[:10]
    eid = hashlib.sha1(rec["example_id"].encode()).hexdigest()[:10]
    return (CLIP_ROOT / rec["film_id"] / f"{eid}.{h}.mp4").resolve()


def _runs(frames: List[int]) -> List[Tuple[int, int]]:
    out = []
    for n in frames:
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def build_clip(rec: dict, pl: dict) -> Path:
    """Cut the reel to the planned frames, in plan order, at the reel's own rate.

    The planned frames are in increasing film order, so ffmpeg's select filter
    (which keeps stream order) yields exactly them; the frame count is checked.
    Encoded like the reel itself (reel.build: libx264 veryfast crf 26 yuv420p)."""
    out = clip_path(rec, pl["frames"])
    if out.exists():
        return out
    assert pl["frames"] == sorted(pl["frames"]), rec["example_id"]
    sel = "+".join(f"between(n\\,{a}\\,{b})" for a, b in _runs(pl["frames"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp.mp4")
    cmd = [FFMPEG, "-y", "-nostdin", "-loglevel", "error",
           "-i", str(R.reel_path(rec["film_id"], SPEC)), "-an",
           "-vf", f"select='{sel}',setpts=N/({SPEC.fps}*TB)",
           "-r", f"{SPEC.fps}", "-fps_mode", "cfr",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
           "-g", "30", "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, check=True)
        got = R._probe_pyav(tmp, count_frames=True).n_frames
        if got != len(pl["frames"]):
            raise RuntimeError(f"clip has {got} frames, planned {len(pl['frames'])}")
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return out


# --------------------------------------------------------------------------- #
def select(smoke: bool) -> Tuple[List[dict], List[dict]]:
    """(questions with video, questions skipped for lack of video)."""
    recs = E.load_records()
    if smoke:
        ids = set(E.smoke_ids(recs))
        recs = [r for r in recs if r["example_id"] in ids]
    return ([r for r in recs if has_video(r["film_id"])],
            [r for r in recs if not has_video(r["film_id"])])


def manifest_path(smoke: bool) -> Path:
    return E.HERE / "inputs" / ("video_plan_smoke.jsonl" if smoke else "video_plan.jsonl")


def cmd_build(args) -> int:
    recs, skipped = select(args.smoke)

    def one(rec):
        try:
            pl = plan(rec)
            path = build_clip(rec, pl)
            text = FP.QUESTION_HEADER + rec["question"]
            if pl["subs"]:
                text = SUBTITLE_HEADER + subtitle_block(pl["subs"]).strip() + text
            leaks = E.leak_check(rec, SYSTEM + "\n" + text)
            return {"example_id": rec["example_id"], "film_id": rec["film_id"],
                    "ok": not leaks, "leaks": leaks, "clip": str(path),
                    "n_frames": len(pl["frames"]), "n_scenes": len(pl["parts"]),
                    "n_fallback_scenes": pl["n_fallback_scenes"], "n_cues": len(pl["subs"]),
                    "clip_seconds": len(pl["frames"]) * STEP,
                    "parts": [{k: p[k] for k in ("scene_id", "t_start", "t_end", "fallback")}
                              | {"n_frames": len(p["frames"])} for p in pl["parts"]]}
        except Exception as exc:
            return {"example_id": rec["example_id"], "film_id": rec["film_id"], "ok": False,
                    "error": f"{type(exc).__name__}: {exc}"[:1000]}

    # one film's reel is probed once (lru_cache) before fanning out over its questions
    for f in sorted({r["film_id"] for r in recs}):
        reel_frames(f)
    rows = parallel_map(one, recs, concurrency=args.workers, desc="clips")
    mp = manifest_path(args.smoke)
    mp.parent.mkdir(parents=True, exist_ok=True)
    with open(mp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        for r in skipped:
            f.write(json.dumps({"example_id": r["example_id"], "film_id": r["film_id"],
                                "ok": False, "error": "no video for this film"}) + "\n")
    bad = [r for r in rows if not r["ok"]]
    nf = [r["n_frames"] for r in rows if r.get("ok")]
    print(f"clips: {len(rows) - len(bad)} ok, {len(bad)} failed, {len(skipped)} without video; "
          f"frames/clip mean {sum(nf) / max(len(nf), 1):.1f} max {max(nf, default=0)}; "
          f"fallback scenes {sum(r.get('n_fallback_scenes', 0) for r in rows)}; "
          f"leaks {sum(1 for r in rows if r.get('leaks'))} -> {mp}")
    for r in bad[:10]:
        print("  FAIL", r["example_id"], r.get("error") or r.get("leaks"))
    return 0 if not bad else 1


def cmd_answer(args) -> int:
    from lfvqa.common.qwen.client import GenerationParams, VLLMClient
    from lfvqa.dataset.script_parsing.qwen_parsers import strip_thinking

    setup_logging()
    recs = {r["example_id"]: r for r in E.load_records()}
    man = [json.loads(l) for l in open(manifest_path(args.smoke))]
    slug = models.artifact_slug(args.model)
    out_dir = E.HERE / ("runs-smoke" if args.smoke else "runs") / SETTING / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    client = VLLMClient(model=models.resolve(args.model).hf_id, base_url=args.base_url)

    def one(m):
        rec = recs[m["example_id"]]
        if not m.get("ok"):
            return {"ok": False, "row": {"example_id": m["example_id"], "film_id": m["film_id"],
                                         "error": m.get("error") or f"leak: {m.get('leaks')}"}}
        try:
            pl = plan(rec)
            subs = subtitle_block(pl["subs"]) if pl["subs"] else None
            text = (SUBTITLE_HEADER + subs.strip() if subs else "") \
                + FP.QUESTION_HEADER + rec["question"].strip()
            clip = Path(m["clip"])
            digest = hashlib.sha1((SYSTEM + "\x00" + text + "\x00" + clip.name).encode()
                                  ).hexdigest()[:12]
            key = f"[{CACHE_NS}]:[{SPEC.id}.evs00.srt]:[{slug}]:[{rec['example_id']}]:[{digest}]"
            hit = get_cached_response(key)
            if hit is None:
                msgs = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": [
                            {"type": "video_url", "video_url": {"url": f"file://{clip}"}},
                            {"type": "text", "text": text}]}]
                ans, usage = client.chat(msgs, params=GenerationParams.instruct(
                    temperature=0.3, max_tokens=1024))
                ans = strip_thinking(ans).strip()
                save_to_cache(key, {"text": ans, "usage": usage})
                hit = {"text": ans, "usage": usage}
            return {"ok": True, "row": {
                "example_id": rec["example_id"], "film_id": rec["film_id"],
                "q_type": rec["q_type"], "question": rec["question"], "answer": hit["text"],
                "source": SETTING, "answer_model": slug, "caption_model": slug,
                "reel": f"cited.{SPEC.id}.evs00", "context_strategy": "full",
                "transcript_chars": len(subs or ""), "n_frames": m["n_frames"],
                "prompt_tokens": (hit.get("usage") or {}).get("prompt_tokens"),
                "cache_key": key}}
        except Exception as exc:
            return {"ok": False, "row": {"example_id": rec["example_id"], "film_id": rec["film_id"],
                                         "error": f"{type(exc).__name__}: {exc}"[:2000]}}

    res = parallel_map(one, man, concurrency=args.concurrency, desc=f"{SETTING} {slug}")
    good = [r["row"] for r in res if r["ok"]]
    bad = [r["row"] for r in res if not r["ok"]]
    with open(out_dir / "answers.jsonl", "w") as f:
        for r in good:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "failures.jsonl", "w") as f:
        for r in bad:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    empty = sum(1 for r in good if not (r["answer"] or "").strip())
    print(f"SUMMARY {SETTING} {slug}: asked {len(man)}  answered {len(good)}  failed {len(bad)}"
          f"  empty {empty}  -> {out_dir}", flush=True)
    return 0 if not bad else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--smoke", action="store_true")
    b.add_argument("--workers", type=int, default=16)
    a = sub.add_parser("answer")
    a.add_argument("--model", required=True)
    a.add_argument("--base-url", required=True)
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--concurrency", type=int, default=16)
    args = p.parse_args()
    return cmd_build(args) if args.cmd == "build" else cmd_answer(args)


if __name__ == "__main__":
    sys.exit(main())
