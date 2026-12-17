"""Registry invariants the sweep depends on.

Every one of these fails *late* if wrong: a sweep is submitted, waits in the
queue, downloads tens of GB of weights, and only then dies — so the cheap place
to catch a bad entry is here.

What is deliberately NOT asserted: that an hf_id exists on the Hub, or that vLLM
supports its architecture. Both need the network or a loaded vLLM. Those were
verified by hand on 2026-07-29 and recorded in each entry's `notes`; re-verify
with `slurm/baselines/sweep.sh --list` plus a real submission.
"""

from __future__ import annotations

import pytest

from lfvqa.baselines import models


class TestSizing:
    def test_every_entry_declares_a_positive_gpu_count(self):
        for key, spec in models.REGISTRY.items():
            assert spec.min_gpus >= 1, key

    def test_tensor_parallel_degrees_are_powers_of_two(self):
        """vLLM shards attention heads across TP ranks; a non-power-of-two
        degree fails at load for every model here."""
        for key, spec in models.REGISTRY.items():
            assert spec.min_gpus & (spec.min_gpus - 1) == 0, f"{key}={spec.min_gpus}"

    def test_bigger_models_do_not_ask_for_fewer_gpus(self):
        """A 235B on one card and a 32B on two would silently be backwards."""
        big = models.REGISTRY["qwen3-vl-235b-a22b"].min_gpus
        mid = models.REGISTRY["qwen3-vl-32b"].min_gpus
        small = models.REGISTRY["qwen3.5-4b"].min_gpus
        assert big > mid > small


class TestResolution:
    def test_every_key_resolves_to_itself(self):
        for key, spec in models.REGISTRY.items():
            assert models.resolve(key).hf_id == spec.hf_id

    def test_hf_ids_are_org_slash_name(self):
        for key, spec in models.REGISTRY.items():
            assert spec.hf_id.count("/") == 1, f"{key}: {spec.hf_id}"

    def test_keys_are_unique_by_hf_id(self):
        """Two keys pointing at one checkpoint would produce two arm directories
        holding the same run, and the comparison would look like a replication."""
        seen: dict = {}
        for key, spec in models.REGISTRY.items():
            assert spec.hf_id not in seen, f"{key} duplicates {seen.get(spec.hf_id)}"
            seen[spec.hf_id] = key

    def test_an_unregistered_id_still_passes_through(self):
        """`--model org/Whatever` must keep working — the registry buys checks,
        not permission. The sweep is what refuses unknown keys, because only
        there does an unknown min_gpus matter."""
        assert models.resolve("org/Whatever").hf_id == "org/Whatever"


class TestModality:
    def test_video_models_are_the_ones_the_video_mode_needs(self):
        """`caption --mode video` refuses a video=False model. Anything marked
        video=True here was checked against vLLM's own module for that
        architecture registering a video modality — not against the model card,
        which routinely advertises video the server will not accept."""
        assert models.REGISTRY["molmo2-8b"].video
        assert models.REGISTRY["keye-vl-1.5-8b"].video
        assert not models.REGISTRY["llama4-scout-17b-16e"].video
        assert not models.REGISTRY["skywork-r1v3-38b"].video

    def test_every_model_accepts_images(self):
        """Keyframe mode is the fallback for every entry, so a model that took
        neither video nor images could never caption anything."""
        for key, spec in models.REGISTRY.items():
            assert spec.images, key

    def test_context_is_large_enough_to_be_plausible(self):
        for key, spec in models.REGISTRY.items():
            assert spec.context >= 8_000, key


class TestFamilyCoverage:
    def test_the_sweep_spans_more_than_one_family(self):
        """The point of the sweep is a cross-family comparison; a registry that
        drifted back to Qwen-only would still pass every other test here."""
        orgs = {s.hf_id.split("/")[0] for s in models.REGISTRY.values()}
        assert len(orgs) >= 5, sorted(orgs)

    @pytest.mark.parametrize("org", ["Qwen", "OpenGVLab", "allenai", "zai-org"])
    def test_expected_families_are_present(self, org):
        assert any(s.hf_id.startswith(f"{org}/") for s in models.REGISTRY.values())


class TestArtifactNaming:
    """The captioner writes a file the transcript stage has to find again.

    They sit at opposite ends of the pipeline and used to derive the filename
    from different strings — the captioner from the resolved checkpoint, the
    reader from whatever key the CLI was given. Where those agree (all of Qwen)
    the split is invisible; where they do not, captioning succeeds, writes 403
    captions, and the next stage reports "no captions" as though nothing ran.
    """

    def test_key_and_hf_id_name_the_same_artifact(self):
        for key, spec in models.REGISTRY.items():
            assert models.artifact_slug(key) == models.artifact_slug(spec.hf_id), key

    def test_the_models_that_exposed_this_stay_covered(self):
        """slug() keeps dots but not underscores, so `Keye-VL-1_5-8B` and the
        alias `keye-vl-1.5-8b` disagree. Naming off the checkpoint fixes it."""
        assert models.artifact_slug("keye-vl-1.5-8b") == "keye-vl-1-5-8b"
        assert models.artifact_slug("Kwai-Keye/Keye-VL-1_5-8B") == "keye-vl-1-5-8b"
        assert models.artifact_slug("internvl3.5-8b") == "internvl3-5-8b"

    def test_existing_qwen_artifacts_keep_their_names(self):
        """Files already on disk were written under these names; changing the
        rule must not orphan a completed run."""
        assert models.artifact_slug("qwen3.5-4b") == "qwen3.5-4b"
        assert models.artifact_slug("qwen3.5-27b") == "qwen3.5-27b"

    def test_two_models_never_share_an_artifact_name(self):
        seen: dict = {}
        for key in models.REGISTRY:
            s = models.artifact_slug(key)
            assert s not in seen, f"{key} and {seen.get(s)} both write {s}"
            seen[s] = key


class TestContextWindowIsTheServedWindow:
    """``context_window`` must report the window the model is SERVED with.

    The failure this pins down cost two films of a 27B arm. ``plan_context``
    calls this to choose between one call and map-reduce; it read the advertised
    ``context`` (256k for Qwen3.6-27B) while the lane served 65536, so a 92k-token
    transcript was labelled "full", sent whole, and rejected with a 400 per
    question. Nothing crashed — the arm just landed short, which on disk looks
    exactly like an interrupted lane.
    """

    def test_serve_max_len_caps_the_advertised_context(self):
        spec = models.REGISTRY["qwen3.6-27b"]
        assert spec.context > spec.serve_max_len, "fixture no longer exercises the bug"
        assert models.context_window("qwen3.6-27b") == spec.serve_max_len

    def test_models_served_as_advertised_are_unchanged(self):
        """No serve_max_len means "serve what the model claims" — and the arms
        already on disk were planned against exactly that number."""
        assert models.REGISTRY["qwen3.5-4b"].serve_max_len is None
        assert models.context_window("qwen3.5-4b") == models.REGISTRY["qwen3.5-4b"].context

    def test_the_smaller_of_the_two_always_wins(self):
        """skywork advertises 32000 and is served at 32768: the cap must not
        RAISE the budget past what the checkpoint actually supports."""
        spec = models.REGISTRY["skywork-r1v3-38b"]
        assert spec.serve_max_len > spec.context
        assert models.context_window("skywork-r1v3-38b") == spec.context

    def test_every_registry_model_plans_within_its_served_window(self):
        for key, spec in models.REGISTRY.items():
            if spec.serve_max_len:
                assert models.context_window(key) <= spec.serve_max_len, key

    def test_hosted_models_are_untouched(self):
        for name, window in models.OPENAI_CONTEXT.items():
            assert models.context_window(name) == window, name
