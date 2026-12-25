"""Module 4: Deterministic Cross-Lingual ASL (SVO) <-> ISL (SOV) Grammar Reordering.

Implements rule-based bidirectional syntactic reordering (PRD Section 7):
  - ASL -> ISL (`asl_to_isl`): SVO / WH-fronted / pre-verbal NEG -> SOV / WH-final / post-verbal NEG
  - ISL -> ASL (`isl_to_asl`): SOV / WH-final / post-verbal NEG -> SVO / WH-fronted / pre-verbal NEG
  - Preserves adjective-noun (ADJ* + NOUN) constituency and leading/trailing INTJ markers.

Also includes a CLI benchmark suite evaluating Word-for-Word Baseline vs. SVO<->SOV
Reordering on `configs/grammar_test_phrases.json` using Exact-Match Accuracy (%)
and corpus BLEU (`sacrebleu`), writing results to `results/grammar_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import sacrebleu

TokenTuple = Tuple[int, str, str]
TokenLike = Union[TokenTuple, Dict[str, Any]]


def _get_pos(tok: TokenLike) -> str:
    if isinstance(tok, dict):
        return str(tok["pos_tag"]).upper()
    return str(tok[2]).upper()


def _get_gloss(tok: TokenLike) -> str:
    if isinstance(tok, dict):
        return str(tok["gloss"]).upper()
    return str(tok[1]).upper()


def _chunk_noun_phrases(tokens: Sequence[TokenLike]) -> List[List[TokenLike]]:
    """Group tokens into contiguous Noun Phrases: [PRON] or [ADJ*, NOUN].

    Standalone ADJ or other tokens that are not followed by a NOUN become
    single-token chunks so no token is ever dropped.
    """
    chunks: List[List[TokenLike]] = []
    i = 0
    n = len(tokens)
    while i < n:
        pos = _get_pos(tokens[i])
        if pos == "PRON":
            chunks.append([tokens[i]])
            i += 1
        elif pos == "ADJ":
            j = i
            while j < n and _get_pos(tokens[j]) == "ADJ":
                j += 1
            if j < n and _get_pos(tokens[j]) == "NOUN":
                chunks.append(list(tokens[i : j + 1]))
                i = j + 1
            else:
                # Predicative/standalone adjectives without a head NOUN
                for k in range(i, j):
                    chunks.append([tokens[k]])
                i = j
        elif pos == "NOUN":
            chunks.append([tokens[i]])
            i += 1
        else:
            chunks.append([tokens[i]])
            i += 1
    return chunks


def _is_np_chunk(chunk: Sequence[TokenLike]) -> bool:
    return bool(chunk) and _get_pos(chunk[-1]) in {"NOUN", "PRON"}


def reorder_phrase(
    tokens: Sequence[TokenLike],
    direction: str = "asl_to_isl",
) -> List[TokenLike]:
    """Reorder a recognized sign sequence between ASL (SVO) and ISL (SOV).

    Args:
        tokens: Sequence of `(concept_id, gloss, pos_tag)` tuples or dicts with
            keys `concept_id`, `gloss`, `pos_tag`.
        direction: `"asl_to_isl"` or `"isl_to_asl"`.

    Returns:
        Reordered list of the original token objects.
    """
    if direction not in {"asl_to_isl", "isl_to_asl"}:
        raise ValueError(f"Unsupported direction '{direction}'. Use 'asl_to_isl' or 'isl_to_asl'.")

    seq = list(tokens)
    if len(seq) <= 1:
        return seq

    # 1. Preserve leading and trailing INTJ markers (e.g., THANK_YOU, HELLO)
    lead_intj: List[TokenLike] = []
    while seq and _get_pos(seq[0]) == "INTJ":
        lead_intj.append(seq.pop(0))

    trail_intj: List[TokenLike] = []
    while seq and _get_pos(seq[-1]) == "INTJ":
        trail_intj.insert(0, seq.pop())

    if len(seq) <= 1:
        return lead_intj + seq + trail_intj

    # 2. Extract WH-question and NEG tokens for clause-boundary placement
    wh_tokens: List[TokenLike] = []
    neg_tokens: List[TokenLike] = []
    core: List[TokenLike] = []
    for tok in seq:
        pos = _get_pos(tok)
        if pos == "WH":
            wh_tokens.append(tok)
        elif pos == "NEG":
            neg_tokens.append(tok)
        else:
            core.append(tok)

    if direction == "asl_to_isl":
        # ASL (SVO / WH-fronted / pre-verbal NEG) -> ISL (SOV / WH-final / post-verbal NEG)
        verb_indices = [idx for idx, t in enumerate(core) if _get_pos(t) == "VERB"]
        if verb_indices:
            v_idx = verb_indices[0]
            before_v = core[:v_idx]
            verb = core[v_idx]
            after_v = core[v_idx + 1 :]
            # Move VERB after object phrase whenever an explicit NOUN/PRON object follows
            has_object = any(_get_pos(t) in {"NOUN", "PRON"} for t in after_v)
            if has_object:
                reordered_core = before_v + after_v + [verb] + neg_tokens
            else:
                reordered_core = before_v + [verb] + neg_tokens + after_v
        else:
            reordered_core = core + neg_tokens

        return lead_intj + reordered_core + wh_tokens + trail_intj

    # direction == "isl_to_asl"
    # ISL (SOV / WH-final / post-verbal NEG) -> ASL (SVO / WH-fronted / pre-verbal NEG)
    verb_indices = [idx for idx, t in enumerate(core) if _get_pos(t) == "VERB"]
    if verb_indices:
        v_idx = verb_indices[-1]
        before_v = core[:v_idx]
        verb = core[v_idx]
        after_v = core[v_idx + 1 :]

        chunks = _chunk_noun_phrases(before_v)
        np_positions = [i for i, ch in enumerate(chunks) if _is_np_chunk(ch)]
        if len(np_positions) >= 2:
            # Final pre-verbal NP is the Object; everything before it is Subject (plus optional Topic)
            obj_chunk_idx = np_positions[-1]
            subj_tokens = [tok for ch in chunks[:obj_chunk_idx] for tok in ch]
            obj_tokens = [tok for ch in chunks[obj_chunk_idx:] for tok in ch]
            reordered_core = subj_tokens + neg_tokens + [verb] + obj_tokens + after_v
        else:
            reordered_core = before_v + neg_tokens + [verb] + after_v
    else:
        reordered_core = neg_tokens + core

    return lead_intj + wh_tokens + reordered_core + trail_intj


_GLOSS_TEXT = {
    "T_SHIRT": "t-shirt",
    "CELL_PHONE": "cell phone",
    "THANK_YOU": "thank you",
    "GOOD_MORNING": "good morning",
}
_PLURAL_SUBJECTS = {"WE", "YOU", "I", "THEY", "SHOES"}
_NO_ARTICLE_NOUNS = {"TIME", "MONEY", "MONDAY", "SUMMER", "FALL", "YEAR"}
_TEMPORAL_TOPICS = {"MONDAY", "SUMMER", "FALL"}
_VERB_3SG = {
    "PAINT": "paints",
    "LOCK": "locks",
    "SIGN": "signs",
    "DREAM": "dreams",
    "GO": "goes",
    "WANT": "wants",
    "HELP": "helps",
    "EAT": "eats",
    "DRINK": "drinks",
    "SEE": "sees",
    "COME": "comes",
    "LIKE": "likes",
    "WORK": "works",
    "SLEEP": "sleeps",
}


def _fmt_gloss(g: str) -> str:
    g_up = g.upper()
    if g_up in _GLOSS_TEXT:
        return _GLOSS_TEXT[g_up]
    if g_up == "MONDAY":
        return "Monday"
    return g_up.lower().replace("_", " ")


def gloss_to_english(tokens: Sequence[TokenLike], source_lang: str = "auto") -> str:
    """Deterministically frame recognized ASL or ISL glosses into natural English (0 ms, 0 MB VRAM).

    Examples:
        `WE HOUSE PAINT` -> `"We paint the house."`
        `SHE BIG DOOR LOCK` -> `"She locks the big door."`
        `BROTHER NEW CAR DREAM` -> `"Brother dreams of the new car."`
    """
    seq = list(tokens)
    if not seq:
        return ""

    # Normalize ISL SOV -> English SVO order automatically if needed
    has_verb = any(_get_pos(t) == "VERB" for t in seq)
    if has_verb:
        if source_lang == "isl":
            seq = reorder_phrase(seq, direction="isl_to_asl")
        elif source_lang == "auto":
            # Detect clause-final VERB preceded by >= 2 NPs (SOV)
            v_idx = max(i for i, t in enumerate(seq) if _get_pos(t) == "VERB")
            pre_nps = [ch for ch in _chunk_noun_phrases(seq[:v_idx]) if _is_np_chunk(ch)]
            if len(pre_nps) >= 2 and v_idx >= len(seq) - 2:
                seq = reorder_phrase(seq, direction="isl_to_asl")

    # Handle leading/trailing INTJ cleanly
    lead_intj: List[str] = []
    while seq and _get_pos(seq[0]) == "INTJ":
        lead_intj.append(_fmt_gloss(_get_gloss(seq.pop(0))))
    trail_intj: List[str] = []
    while seq and _get_pos(seq[-1]) == "INTJ":
        trail_intj.insert(0, _fmt_gloss(_get_gloss(seq.pop())))

    if not seq:
        sent = " ".join(lead_intj + trail_intj)
        return (sent[0].upper() + sent[1:] + ".") if sent else ""

    # Optional leading temporal topic (MONDAY / SUMMER / FALL)
    topic_prefix = ""
    if len(seq) >= 3 and _get_gloss(seq[0]) in _TEMPORAL_TOPICS and _get_pos(seq[1]) in {"PRON", "NOUN", "ADJ"}:
        t_word = _get_gloss(seq.pop(0))
        topic_prefix = f"On {_fmt_gloss(t_word)}," if t_word == "MONDAY" else f"In {_fmt_gloss(t_word)},"

    verb_indices = [i for i, t in enumerate(seq) if _get_pos(t) == "VERB"]
    words_out: List[str] = []

    if verb_indices:
        v_idx = verb_indices[0]
        subj_toks = seq[:v_idx]
        verb_tok = seq[v_idx]
        obj_toks = seq[v_idx + 1 :]

        # Determine 3rd-person singular subject for English verb conjugation
        subj_head = _get_gloss(subj_toks[-1]) if subj_toks else ""
        is_3sg = bool(subj_toks) and (subj_head not in _PLURAL_SUBJECTS)

        # Render subject tokens
        if subj_toks:
            words_out.extend(_fmt_gloss(_get_gloss(t)) for t in subj_toks)

        # Render verb (with 3sg agreement & "dream of" when transitive)
        v_gloss = _get_gloss(verb_tok)
        v_word = _VERB_3SG.get(v_gloss, v_gloss.lower() + "s") if is_3sg else _fmt_gloss(v_gloss)
        words_out.append(v_word)
        if v_gloss == "DREAM" and any(_get_pos(t) in {"NOUN", "PRON"} for t in obj_toks):
            words_out.append("of")

        # Render object phrase with natural "the" before concrete nouns
        if obj_toks:
            obj_has_noun = any(_get_pos(t) == "NOUN" for t in obj_toks)
            obj_head = _get_gloss(obj_toks[-1])
            if obj_has_noun and obj_head not in _NO_ARTICLE_NOUNS and _get_pos(obj_toks[0]) in {"ADJ", "NOUN"}:
                words_out.append("the")
            words_out.extend(_fmt_gloss(_get_gloss(t)) for t in obj_toks)
    else:
        words_out.extend(_fmt_gloss(_get_gloss(t)) for t in seq)

    parts: List[str] = []
    if lead_intj:
        parts.append(" ".join(lead_intj) + ",")
    if topic_prefix:
        parts.append(topic_prefix)
    if words_out:
        parts.append(" ".join(words_out))
    if trail_intj:
        parts.append(", " + " ".join(trail_intj))

    sentence = " ".join(parts).replace(" ,", ",").strip()
    if not sentence:
        return ""
    sentence = sentence[0].upper() + sentence[1:]
    punct = "?" if any(_get_pos(t) == "WH" for t in tokens) else "."
    if not sentence.endswith((".", "?", "!")):
        sentence += punct
    return sentence


def load_concept_lookup(config_path: Path) -> Dict[str, TokenTuple]:
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper())
        for c in concepts
    }


def evaluate_direction(
    phrases: List[dict],
    lookup: Dict[str, TokenTuple],
    direction: str,
) -> Dict[str, Any]:
    src_key = "asl_gloss" if direction == "asl_to_isl" else "isl_gloss"
    tgt_key = "isl_gloss" if direction == "asl_to_isl" else "asl_gloss"

    refs: List[str] = []
    base_hyps: List[str] = []
    reord_hyps: List[str] = []
    base_exact = 0
    reord_exact = 0
    mismatches: List[dict] = []

    t0 = time.perf_counter()
    for item in phrases:
        src_glosses = [g.upper() for g in item[src_key]]
        tgt_glosses = [g.upper() for g in item[tgt_key]]

        src_tokens = [lookup[g] for g in src_glosses]
        out_tokens = reorder_phrase(src_tokens, direction=direction)
        out_glosses = [_get_gloss(t) for t in out_tokens]

        src_str = " ".join(src_glosses)
        tgt_str = " ".join(tgt_glosses)
        out_str = " ".join(out_glosses)

        refs.append(tgt_str)
        base_hyps.append(src_str)
        reord_hyps.append(out_str)

        if src_glosses == tgt_glosses:
            base_exact += 1
        if out_glosses == tgt_glosses:
            reord_exact += 1
        else:
            mismatches.append(
                {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "source": src_glosses,
                    "predicted": out_glosses,
                    "reference": tgt_glosses,
                }
            )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    n = len(phrases)
    base_bleu = float(sacrebleu.corpus_bleu(base_hyps, [refs]).score)
    reord_bleu = float(sacrebleu.corpus_bleu(reord_hyps, [refs]).score)
    base_em = (base_exact / n) * 100.0
    reord_em = (reord_exact / n) * 100.0

    return {
        "num_phrases": n,
        "baseline": {
            "exact_match_count": base_exact,
            "exact_match_pct": round(base_em, 2),
            "bleu": round(base_bleu, 2),
        },
        "reordered": {
            "exact_match_count": reord_exact,
            "exact_match_pct": round(reord_em, 2),
            "bleu": round(reord_bleu, 2),
        },
        "delta": {
            "exact_match_pct": round(reord_em - base_em, 2),
            "bleu": round(reord_bleu - base_bleu, 2),
        },
        "avg_latency_ms": round(elapsed_ms / max(1, n), 4),
        "mismatches": mismatches,
    }


def run_wh_neg_unit_checks() -> None:
    """Verify PRD Section 7.2 WH-question & NEG rules for future vocabulary expansion."""
    cases = [
        (
            "asl_to_isl",
            [(0, "I", "PRON"), (1, "WANT", "VERB"), (2, "WATER", "NOUN")],
            ["I", "WATER", "WANT"],
        ),
        (
            "asl_to_isl",
            [(0, "WHAT", "WH"), (1, "YOUR", "PRON"), (2, "NAME", "NOUN")],
            ["YOUR", "NAME", "WHAT"],
        ),
        (
            "asl_to_isl",
            [(0, "I", "PRON"), (1, "NOT", "NEG"), (2, "EAT", "VERB"), (3, "FOOD", "NOUN")],
            ["I", "FOOD", "EAT", "NOT"],
        ),
        (
            "isl_to_asl",
            [(0, "I", "PRON"), (1, "HOME", "NOUN"), (2, "GO", "VERB")],
            ["I", "GO", "HOME"],
        ),
        (
            "isl_to_asl",
            [(0, "DOCTOR", "NOUN"), (1, "WHERE", "WH")],
            ["WHERE", "DOCTOR"],
        ),
        (
            "isl_to_asl",
            [(0, "I", "PRON"), (1, "FOOD", "NOUN"), (2, "EAT", "VERB"), (3, "NOT", "NEG")],
            ["I", "NOT", "EAT", "FOOD"],
        ),
    ]
    for direction, inp, expected in cases:
        got = [_get_gloss(t) for t in reorder_phrase(inp, direction=direction)]
        assert got == expected, f"WH/NEG check failed ({direction}): got {got}, expected {expected}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ASL <-> ISL SVO/SOV grammar reorderer.")
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--phrases", type=Path, default=Path("configs/grammar_test_phrases.json"))
    parser.add_argument("--out", type=Path, default=Path("results/grammar_metrics.json"))
    args = parser.parse_args()

    run_wh_neg_unit_checks()

    lookup = load_concept_lookup(args.config)
    phrases: List[dict] = json.loads(args.phrases.read_text(encoding="utf-8"))

    # Strictly verify every gloss in every test phrase belongs to configs/concept_map.json
    for item in phrases:
        for key in ("asl_gloss", "isl_gloss"):
            for g in item[key]:
                if g.upper() not in lookup:
                    raise ValueError(f"Phrase #{item.get('id')} uses unknown gloss '{g}' not in {args.config}")

    asl_to_isl = evaluate_direction(phrases, lookup, "asl_to_isl")
    isl_to_asl = evaluate_direction(phrases, lookup, "isl_to_asl")

    overall_base_em = round(
        (asl_to_isl["baseline"]["exact_match_pct"] + isl_to_asl["baseline"]["exact_match_pct"]) / 2.0,
        2,
    )
    overall_reord_em = round(
        (asl_to_isl["reordered"]["exact_match_pct"] + isl_to_asl["reordered"]["exact_match_pct"]) / 2.0,
        2,
    )
    overall_base_bleu = round(
        (asl_to_isl["baseline"]["bleu"] + isl_to_asl["baseline"]["bleu"]) / 2.0,
        2,
    )
    overall_reord_bleu = round(
        (asl_to_isl["reordered"]["bleu"] + isl_to_asl["reordered"]["bleu"]) / 2.0,
        2,
    )

    report = {
        "benchmark_file": str(args.phrases).replace("\\", "/"),
        "vocab_size": len(lookup),
        "num_phrases_per_direction": len(phrases),
        "wh_neg_prd_unit_checks_passed": True,
        "asl_to_isl": asl_to_isl,
        "isl_to_asl": isl_to_asl,
        "macro_average": {
            "baseline_exact_match_pct": overall_base_em,
            "reordered_exact_match_pct": overall_reord_em,
            "exact_match_gain_pct": round(overall_reord_em - overall_base_em, 2),
            "baseline_bleu": overall_base_bleu,
            "reordered_bleu": overall_reord_bleu,
            "bleu_gain": round(overall_reord_bleu - overall_base_bleu, 2),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 82)
    print(f"CROSS-LINGUAL GRAMMAR BENCHMARK ({len(phrases)} Bilingual Phrases, Locked 50-Word Vocab)")
    print("=" * 82)
    print(
        f"{'Direction':<14} | {'System':<22} | {'Exact-Match':>13} | {'sacreBLEU':>10} | {'Latency/Phrase':>14}"
    )
    print("-" * 82)
    for label, res in [("ASL -> ISL", asl_to_isl), ("ISL -> ASL", isl_to_asl)]:
        b = res["baseline"]
        r = res["reordered"]
        print(
            f"{label:<14} | {'Word-for-Word Baseline':<22} | "
            f"{b['exact_match_pct']:6.2f}% ({b['exact_match_count']:2d}/{res['num_phrases']}) | "
            f"{b['bleu']:10.2f} | {'0.0000 ms':>14}"
        )
        print(
            f"{label:<14} | {'SVO <-> SOV Reorderer':<22} | "
            f"{r['exact_match_pct']:6.2f}% ({r['exact_match_count']:2d}/{res['num_phrases']}) | "
            f"{r['bleu']:10.2f} | {res['avg_latency_ms']:11.4f} ms"
        )
        print("-" * 82)
    ma = report["macro_average"]
    print(
        f"MACRO GAIN     : Exact-Match {ma['baseline_exact_match_pct']:.2f}% -> "
        f"{ma['reordered_exact_match_pct']:.2f}% (+{ma['exact_match_gain_pct']:.2f} pp) | "
        f"BLEU {ma['baseline_bleu']:.2f} -> {ma['reordered_bleu']:.2f} (+{ma['bleu_gain']:.2f})"
    )
    print("PRD WH/NEG CHECKS: PASSED (6/6 rules verified for future WH/NEG expansion)")
    print(f"Saved metrics  : {args.out}")
    print("=" * 82)


if __name__ == "__main__":
    main()
