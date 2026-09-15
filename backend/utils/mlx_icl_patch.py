"""Patch mlx_audio Qwen3-TTS ICL to trim the exact reference length.

Upstream mlx_audio==0.4.1 in Model._generate_icl does:

    cut = int(ref_len / max(total_len, 1) * audio.shape[0])
    audio = audio[cut:]

The proportional estimate is off (codec upsampling is not linear in
token counts), leaving a remnant of the reference audio in the output.
We replace it with an exact measurement: decode `ref_codes` alone and
use its decoded length as the cut.
"""

import logging

logger = logging.getLogger(__name__)

_PATCHED = False


def patch_mlx_audio_icl_exact_trim() -> bool:
    global _PATCHED
    if _PATCHED:
        return False
    try:
        import mlx.core as mx  # noqa: F401
        from mlx_audio.tts.models.qwen3_tts.qwen3_tts import Model
    except ImportError as e:
        logger.debug("mlx_audio not installed, skipping ICL patch: %s", e)
        return False

    import inspect
    import textwrap

    try:
        src = inspect.getsource(Model._generate_icl)
    except OSError as e:
        logger.warning("Could not get source for Model._generate_icl: %s", e)
        return False

    if "exact_cut" in src or "EXACT_TRIM_PATCH" in src:
        logger.info("ICL patch already applied")
        _PATCHED = True
        return False

    # Target proportional block — exactly as in 0.4.1 wheel
    old_block = (
        "        # Remove the reference audio portion using proportional trimming\n"
        "        # (matches official implementation)\n"
        "        cut = int(ref_len / max(total_len, 1) * audio.shape[0])\n"
        "        if cut > 0 and cut < audio.shape[0]:\n"
        "            audio = audio[cut:]"
    )

    new_block = (
        "        # EXACT_TRIM_PATCH: decode ref_codes alone to get true\n"
        "        # decoded length instead of proportional estimate\n"
        "        try:\n"
        "            _ref_codes_t = mx.transpose(ref_codes, (0, 2, 1))\n"
        "            _ref_decoded, _ref_lens = self.speech_tokenizer.decode(_ref_codes_t)\n"
        "            exact_cut = int(_ref_lens[0])\n"
        "            if 0 < exact_cut < audio.shape[0]:\n"
        "                cut = exact_cut\n"
        "            else:\n"
        "                cut = int(ref_audio.shape[0]) if hasattr(ref_audio, \"shape\") else int(ref_len / max(total_len, 1) * audio.shape[0])\n"
        "        except Exception:\n"
        "            cut = int(ref_len / max(total_len, 1) * audio.shape[0])\n"
        "        if cut > 0 and cut < audio.shape[0]:\n"
        "            audio = audio[cut:]"
    )

    if old_block not in src:
        logger.warning("ICL patch: proportional block not found — upstream may have changed; skipping")
        return False

    patched_src = src.replace(old_block, new_block)
    patched_src = textwrap.dedent(patched_src)

    import mlx_audio.tts.models.qwen3_tts.qwen3_tts as mod

    # Prepare namespace with required imports already in module
    namespace = dict(mod.__dict__)
    # Ensure `mx` is available (it is already imported in module)
    try:
        exec(patched_src, namespace)
        patched_fn = namespace["_generate_icl"]
    except Exception as e:
        logger.warning("ICL patch exec failed: %s", e, exc_info=True)
        return False

    Model._generate_icl = patched_fn  # type: ignore
    _PATCHED = True
    logger.info("Patched mlx_audio Model._generate_icl for exact reference trim")
    return True
