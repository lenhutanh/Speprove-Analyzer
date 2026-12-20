import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from analyzer.config.pronunciation_limits import (
    PRONUNCIATION_LIMITS,
    EditOp,
    PronunciationAccent,
)
from analyzer.pronunciation.g2p import CanonicalPhone, CanonicalPronunciation

_NEG_INF_F32 = np.float32(PRONUNCIATION_LIMITS.log_zero)
_NEG_INF = float(PRONUNCIATION_LIMITS.log_zero)
_LOG_ZERO_HALF = _NEG_INF * 0.5


@dataclass(frozen=True)
class PhoneScore:
    symbol: str
    expected_ipa: str
    spoken_ipa: str
    gop: float
    edit_op: EditOp
    is_vowel: bool
    offset: float
    duration: float


@dataclass(frozen=True)
class WordScore:
    word_index: int
    word: str
    offset: float
    duration: float
    gop_mean: float
    expected_ipa: str
    spoken_ipa: str
    edit_op: EditOp
    phonemes: tuple[PhoneScore, ...]


@dataclass(frozen=True)
class PronunciationAnalysis:
    model_name: str
    accent_matched: PronunciationAccent
    audio_duration: float
    speech_duration: float
    gop_mean: float
    gop_std: float
    npvi_vowel: float | None
    words: tuple[WordScore, ...]


def _clamp_gop(value: float) -> float:
    if not math.isfinite(value):
        return PRONUNCIATION_LIMITS.min_gop
    return float(max(PRONUNCIATION_LIMITS.min_gop, min(0.0, value)))


def _extended_states(token_ids: list[int], blank_id: int) -> NDArray[np.int32]:
    num_tokens = len(token_ids)
    ext = np.full(2 * num_tokens + 1, blank_id, dtype=np.int32)
    ext[1::2] = np.asarray(token_ids, dtype=np.int32)
    return ext


def _skip_mask(ext: NDArray[np.int32]) -> NDArray[np.bool_]:
    num_states = ext.shape[0]
    mask = np.zeros(num_states, dtype=np.bool_)
    if num_states >= 4:
        idx = np.arange(3, num_states, 2)
        mask[idx] = ext[idx] != ext[idx - 2]
    return mask


def _ctc_forward(
    log_probs: NDArray[np.float64],
    ext: NDArray[np.int32],
    can_skip: NDArray[np.bool_],
) -> NDArray[np.float64]:
    num_frames = log_probs.shape[0]
    num_states = ext.shape[0]
    alpha = np.full((num_frames, num_states), _NEG_INF, dtype=np.float64)
    alpha[0, 0] = log_probs[0, ext[0]]
    if num_states > 1:
        alpha[0, 1] = log_probs[0, ext[1]]

    skip_idx = np.nonzero(can_skip)[0]
    for t in range(1, num_frames):
        prev = alpha[t - 1]
        cur = prev.copy()
        cur[1:] = np.logaddexp(cur[1:], prev[:-1])
        if skip_idx.size > 0:
            cur[skip_idx] = np.logaddexp(cur[skip_idx], prev[skip_idx - 2])
        alpha[t] = cur + log_probs[t, ext]
    return alpha


def _ctc_backward(
    log_probs: NDArray[np.float64],
    ext: NDArray[np.int32],
    can_skip: NDArray[np.bool_],
) -> NDArray[np.float64]:
    num_frames = log_probs.shape[0]
    num_states = ext.shape[0]
    beta = np.full((num_frames, num_states), _NEG_INF, dtype=np.float64)
    beta[num_frames - 1, num_states - 1] = 0.0
    if num_states > 1:
        beta[num_frames - 1, num_states - 2] = 0.0

    skip_from_idx = np.nonzero(can_skip)[0] - 2
    for t in range(num_frames - 2, -1, -1):
        nxt = beta[t + 1] + log_probs[t + 1, ext]
        cur = nxt.copy()
        cur[:-1] = np.logaddexp(cur[:-1], nxt[1:])
        if skip_from_idx.size > 0:
            cur[skip_from_idx] = np.logaddexp(cur[skip_from_idx], nxt[skip_from_idx + 2])
        beta[t] = cur
    return beta


def _logsumexp_1d(values: NDArray[np.float64]) -> float:
    if values.size == 0:
        return _NEG_INF
    peak = float(np.max(values))
    if peak <= _LOG_ZERO_HALF:
        return _NEG_INF
    return peak + float(np.log(np.sum(np.exp(values - peak))))


def _phone_token_ids(
    vocab_size: int,
    blank_id: int,
    special_token_ids: frozenset[int],
) -> NDArray[np.int32]:
    keep = np.ones(vocab_size, dtype=np.bool_)
    for special_id in special_token_ids:
        if 0 <= special_id < vocab_size:
            keep[special_id] = False
    if 0 <= blank_id < vocab_size:
        keep[blank_id] = False
    ids = np.nonzero(keep)[0].astype(np.int32)
    if ids.size == 0:
        return np.arange(vocab_size, dtype=np.int32)
    return ids


def _max_non_blank_log_prob(
    log_probs: NDArray[np.float32],
    blank_id: int,
    special_token_ids: frozenset[int],
) -> NDArray[np.float32]:
    phone_ids = _phone_token_ids(log_probs.shape[1], blank_id, special_token_ids)
    return np.max(log_probs[:, phone_ids], axis=1).astype(np.float32)


def ctc_viterbi_align(
    log_probs: NDArray[np.float32],
    token_ids: list[int],
    blank_id: int = 0,
) -> list[tuple[int, int]]:
    num_frames = log_probs.shape[0]
    num_tokens = len(token_ids)
    if num_tokens == 0 or num_frames == 0:
        return []

    ext = _extended_states(token_ids, blank_id)
    can_skip = _skip_mask(ext)
    num_states = ext.shape[0]

    prev = np.full(num_states, _NEG_INF_F32, dtype=np.float32)
    prev[0] = log_probs[0, ext[0]]
    if num_states > 1:
        prev[1] = log_probs[0, ext[1]]

    back_step = np.zeros((num_frames, num_states), dtype=np.int8)
    skip_idx = np.nonzero(can_skip)[0]

    for t in range(1, num_frames):
        best_score = prev.copy()
        step = np.zeros(num_states, dtype=np.int8)

        from_prev = prev[:-1]
        better_prev = from_prev > best_score[1:]
        best_score[1:] = np.where(better_prev, from_prev, best_score[1:])
        step[1:] = np.where(better_prev, np.int8(1), step[1:])

        if skip_idx.size > 0:
            from_skip = prev[skip_idx - 2]
            better_skip = from_skip > best_score[skip_idx]
            best_score[skip_idx] = np.where(better_skip, from_skip, best_score[skip_idx])
            step[skip_idx] = np.where(better_skip, np.int8(2), step[skip_idx])

        prev = best_score + log_probs[t, ext]
        back_step[t] = step

    end_state = num_states - 1
    if num_states > 1 and prev[num_states - 2] > prev[end_state]:
        end_state = num_states - 2

    path = np.zeros(num_frames, dtype=np.int32)
    cur_state = end_state
    for t in range(num_frames - 1, -1, -1):
        path[t] = cur_state
        cur_state = max(0, cur_state - int(back_step[t, cur_state]))

    spans: list[tuple[int, int]] = []
    last_frame = 0
    for token_idx in range(num_tokens):
        target_state = 2 * token_idx + 1
        frames = np.nonzero(path == target_state)[0]
        if frames.size > 0:
            start_f = int(frames[0])
            end_f = int(frames[-1]) + 1
            last_frame = end_f
            spans.append((start_f, end_f))
        else:
            fallback_start = min(last_frame, num_frames - 1)
            fallback_end = min(fallback_start + 1, num_frames)
            spans.append((fallback_start, fallback_end))
    return spans


def _expand_phone_spans(
    raw_spans: list[tuple[int, int]],
    word_ids: list[int],
    num_frames: int,
) -> list[tuple[int, int]]:
    count = len(raw_spans)
    if count == 0:
        return []

    starts = [span[0] for span in raw_spans]
    ends = [span[1] for span in raw_spans]
    cap = PRONUNCIATION_LIMITS.max_phone_expansion_frames
    edge_cap = PRONUNCIATION_LIMITS.inter_word_edge_frames
    gap_div = PRONUNCIATION_LIMITS.inter_word_gap_divisor

    for idx in range(count - 1):
        gap = starts[idx + 1] - ends[idx]
        if gap <= 0:
            continue
        if word_ids[idx] == word_ids[idx + 1]:
            half = gap // 2
            left_add = min(half, cap)
            right_add = min(gap - half, cap)
            ends[idx] = min(starts[idx + 1], ends[idx] + left_add)
            starts[idx + 1] = max(ends[idx], starts[idx + 1] - right_add)
        else:
            edge = min(gap // gap_div, edge_cap)
            ends[idx] = min(starts[idx + 1], ends[idx] + edge)
            starts[idx + 1] = max(ends[idx], starts[idx + 1] - edge)

    return [
        (max(0, min(s, num_frames - 1)), max(min(e, num_frames), min(s + 1, num_frames)))
        for s, e in zip(starts, ends, strict=True)
    ]


def _deletion_log_likelihood(
    lp: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    token_ids: list[int],
    index: int,
    blank_id: int,
) -> float:
    num_frames = lp.shape[0]
    num_tokens = len(token_ids)
    if num_tokens == 1:
        return float(np.sum(lp[:, blank_id]))
    if index == 0:
        next_tok = token_ids[1]
        terms = np.empty(num_frames, dtype=np.float64)
        terms[0] = lp[0, next_tok] + beta[0, 3]
        if num_frames > 1:
            terms[1:] = alpha[:-1, 0] + lp[1:, next_tok] + beta[1:, 3]
        return _logsumexp_1d(terms)
    if index == num_tokens - 1:
        return float(
            np.logaddexp(
                alpha[num_frames - 1, 2 * num_tokens - 3],
                alpha[num_frames - 1, 2 * num_tokens - 2],
            )
        )
    prev_tok = token_ids[index - 1]
    next_tok = token_ids[index + 1]
    if prev_tok == next_tok:
        src = alpha[:-1, 2 * index]
    else:
        src = np.logaddexp(alpha[:-1, 2 * index], alpha[:-1, 2 * index - 1])
    terms = src + lp[1:, next_tok] + beta[1:, 2 * index + 3]
    return _logsumexp_1d(terms)


def _substitution_and_occ(
    lp: NDArray[np.float64],
    phone_lp: NDArray[np.float64],
    cum_max: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    token_ids: list[int],
    pid_to_col: dict[int, int],
    index: int,
    blank_id: int,
    total_ll: float,
    ll_del: float,
) -> tuple[float, float]:
    num_frames = lp.shape[0]
    num_tokens = len(token_ids)
    num_phones = phone_lp.shape[1]

    in_same = np.full(num_frames, _NEG_INF, dtype=np.float64)
    if index == 0:
        in_same[0] = 0.0
    if num_frames > 1:
        in_same[1:] = alpha[:-1, 2 * index]

    if index == 0:
        in_diff = in_same
    else:
        in_diff = np.full(num_frames, _NEG_INF, dtype=np.float64)
        if num_frames > 1:
            in_diff[1:] = np.logaddexp(alpha[:-1, 2 * index], alpha[:-1, 2 * index - 1])

    out_same = np.full(num_frames, _NEG_INF, dtype=np.float64)
    if index == num_tokens - 1:
        out_same[num_frames - 1] = 0.0
    if num_frames > 1:
        out_same[:-1] = lp[1:, blank_id] + beta[1:, 2 * index + 2]

    if index == num_tokens - 1:
        out_diff = out_same
    else:
        out_diff = np.full(num_frames, _NEG_INF, dtype=np.float64)
        if num_frames > 1:
            out_diff[:-1] = np.logaddexp(
                out_same[:-1],
                lp[1:, token_ids[index + 1]] + beta[1:, 2 * index + 3],
            )

    a_vec = in_diff - cum_max[:-1]
    b_vec = out_diff + cum_max[1:]
    pref_max_a = np.maximum.accumulate(a_vec)
    suff_max_b = np.maximum.accumulate(b_vec[::-1])[::-1]
    entry_ub = a_vec + suff_max_b
    exit_ub = pref_max_a + b_vec
    ref_ll = max(total_ll, ll_del)
    threshold = ref_ll - PRONUNCIATION_LIMITS.gop_prune_margin
    valid_entries = np.nonzero(entry_ub >= threshold)[0]
    valid_exits = np.nonzero(exit_ub >= threshold)[0]

    if valid_entries.size == 0 or valid_exits.size == 0:
        return max(total_ll, ll_del), 0.0

    t_lo = int(valid_entries[0])
    t_hi = int(valid_exits[-1])
    if t_hi < t_lo:
        return max(total_ll, ll_del), 0.0

    win_len = t_hi - t_lo + 1
    prev_col = pid_to_col.get(token_ids[index - 1], -1) if index > 0 else -1
    next_col = pid_to_col.get(token_ids[index + 1], -1) if index < num_tokens - 1 else -1

    h_arr = np.empty((win_len, num_phones), dtype=np.float64)
    h_prev = np.full(num_phones, _NEG_INF, dtype=np.float64)
    for idx_t in range(win_len):
        t = t_lo + idx_t
        enter = np.full(num_phones, in_diff[t], dtype=np.float64)
        if prev_col >= 0:
            enter[prev_col] = in_same[t]
        h_cur = np.logaddexp(h_prev, enter) + phone_lp[t]
        h_arr[idx_t] = h_cur
        h_prev = h_cur

    b_arr = np.empty((win_len, num_phones), dtype=np.float64)
    out_arr = np.empty((win_len, num_phones), dtype=np.float64)
    b_next = np.full(num_phones, _NEG_INF, dtype=np.float64)
    for idx_t in range(win_len - 1, -1, -1):
        t = t_lo + idx_t
        leave = np.full(num_phones, out_diff[t], dtype=np.float64)
        if next_col >= 0:
            leave[next_col] = out_same[t]
        out_arr[idx_t] = leave
        b_cur = leave if idx_t == win_len - 1 else np.logaddexp(leave, phone_lp[t + 1] + b_next)
        b_arr[idx_t] = b_cur
        b_next = b_cur

    exit_lp = h_arr + out_arr
    max_exit = np.max(exit_lp, axis=0)
    valid_col = max_exit > _LOG_ZERO_HALF
    ll_sub = np.full(num_phones, _NEG_INF, dtype=np.float64)
    if np.any(valid_col):
        ll_sub[valid_col] = max_exit[valid_col] + np.log(
            np.sum(np.exp(exit_lp[:, valid_col] - max_exit[valid_col]), axis=0)
        )

    ll_sub_total = _logsumexp_1d(ll_sub)
    ll_denom = float(np.logaddexp(ll_sub_total, ll_del))
    if ll_denom < total_ll:
        ll_denom = total_ll

    occ_log = h_arr + b_arr - ll_denom
    occ = float(np.sum(np.exp(np.clip(occ_log, PRONUNCIATION_LIMITS.log_gamma_min, 0.0))))
    return ll_denom, occ


def _compute_gop_sf_window(
    log_probs: NDArray[np.float32],
    token_ids: list[int],
    blank_id: int,
    special_token_ids: frozenset[int],
    normalize_by_occ: bool = True,
) -> tuple[list[float], float]:
    num_frames = log_probs.shape[0]
    num_tokens = len(token_ids)
    if num_tokens == 0 or num_frames == 0:
        return [], _NEG_INF

    if num_frames < num_tokens:
        max_nb = _max_non_blank_log_prob(log_probs, blank_id, special_token_ids)
        fallback_scores = []
        for idx, token_id in enumerate(token_ids):
            frame_idx = min(int(idx * num_frames / num_tokens), num_frames - 1)
            diff = float(log_probs[frame_idx, token_id] - max_nb[frame_idx])
            fallback_scores.append(_clamp_gop(diff))
        return fallback_scores, float(sum(fallback_scores))

    lp = log_probs.astype(np.float64)
    ext = _extended_states(token_ids, blank_id)
    can_skip = _skip_mask(ext)
    alpha = _ctc_forward(lp, ext, can_skip)
    beta = _ctc_backward(lp, ext, can_skip)

    num_states = ext.shape[0]
    total_ll = float(
        np.logaddexp(
            alpha[num_frames - 1, num_states - 1],
            alpha[num_frames - 1, num_states - 2],
        )
    )
    if not math.isfinite(total_ll) or total_ll <= _LOG_ZERO_HALF:
        return [PRONUNCIATION_LIMITS.min_gop] * num_tokens, _NEG_INF

    phone_ids = _phone_token_ids(lp.shape[1], blank_id, special_token_ids)
    phone_lp = lp[:, phone_ids]
    pid_to_col = {int(pid): col for col, pid in enumerate(phone_ids.tolist())}
    max_phone_lp = np.max(phone_lp, axis=1)
    cum_max = np.zeros(num_frames + 1, dtype=np.float64)
    cum_max[1:] = np.cumsum(max_phone_lp)

    min_occ = PRONUNCIATION_LIMITS.gop_min_occ_norm
    scores: list[float] = []
    for index in range(num_tokens):
        ll_del = _deletion_log_likelihood(lp, alpha, beta, token_ids, index, blank_id)
        ll_denom, occ = _substitution_and_occ(
            lp=lp,
            phone_lp=phone_lp,
            cum_max=cum_max,
            alpha=alpha,
            beta=beta,
            token_ids=token_ids,
            pid_to_col=pid_to_col,
            index=index,
            blank_id=blank_id,
            total_ll=total_ll,
            ll_del=ll_del,
        )
        raw_gop = total_ll - ll_denom
        score = raw_gop / max(occ, min_occ) if normalize_by_occ else raw_gop
        scores.append(_clamp_gop(score))
    return scores, total_ll


def compute_gop_sf(
    log_probs: NDArray[np.float32],
    token_ids: list[int],
    viterbi_spans: list[tuple[int, int]] | None = None,
    blank_id: int = 0,
    special_token_ids: frozenset[int] = frozenset({0}),
    normalize_by_occ: bool = True,
) -> tuple[list[float], float]:
    num_frames = log_probs.shape[0]
    num_tokens = len(token_ids)
    if num_tokens == 0 or num_frames == 0:
        return [], _NEG_INF

    if (
        num_frames <= PRONUNCIATION_LIMITS.gop_window_max_frames
        and num_tokens <= PRONUNCIATION_LIMITS.gop_window_max_phones
    ):
        return _compute_gop_sf_window(
            log_probs,
            token_ids,
            blank_id,
            special_token_ids,
            normalize_by_occ=normalize_by_occ,
        )

    spans = (
        viterbi_spans
        if viterbi_spans is not None
        else ctc_viterbi_align(log_probs, token_ids, blank_id)
    )
    max_phones = PRONUNCIATION_LIMITS.gop_window_max_phones
    max_frames = PRONUNCIATION_LIMITS.gop_window_max_frames
    pad = PRONUNCIATION_LIMITS.gop_window_pad_frames

    all_scores: list[float] = []
    total_ll = 0.0
    cursor = 0
    while cursor < num_tokens:
        end_idx = min(cursor + max_phones, num_tokens)
        win_start = max(0, spans[cursor][0] - pad)
        while end_idx > cursor + 1:
            win_end = min(num_frames, spans[end_idx - 1][1] + pad)
            if win_end - win_start <= max_frames:
                break
            end_idx = cursor + max(1, (end_idx - cursor) // 2)
        win_end = min(
            num_frames,
            max(spans[end_idx - 1][1] + pad, win_start + (end_idx - cursor)),
        )
        if win_end - win_start > max_frames:
            win_end = min(num_frames, win_start + max_frames)

        sub_scores, sub_ll = _compute_gop_sf_window(
            log_probs[win_start:win_end],
            token_ids[cursor:end_idx],
            blank_id,
            special_token_ids,
            normalize_by_occ=normalize_by_occ,
        )
        all_scores.extend(sub_scores)
        total_ll += sub_ll
        cursor = end_idx

    return all_scores, total_ll


def compute_gop_sa(
    log_probs: NDArray[np.float32],
    token_ids: list[int],
    viterbi_spans: list[tuple[int, int]],
    blank_id: int = 0,
    special_token_ids: frozenset[int] = frozenset({0}),
) -> list[float]:
    if not token_ids or log_probs.shape[0] == 0:
        return []
    max_nb = _max_non_blank_log_prob(log_probs, blank_id, special_token_ids)
    scores: list[float] = []
    for token_id, (start_f, end_f) in zip(token_ids, viterbi_spans, strict=True):
        seg_end = max(end_f, start_f + 1)
        seg_diff = log_probs[start_f:seg_end, token_id] - max_nb[start_f:seg_end]
        scores.append(_clamp_gop(float(np.mean(seg_diff))))
    return scores


def greedy_decode_phones(
    log_probs: NDArray[np.float32],
    id_to_token: dict[int, str],
    blank_id: int = 0,
    special_token_ids: frozenset[int] = frozenset({0}),
) -> list[str]:
    if log_probs.shape[0] == 0:
        return []
    best_ids = np.argmax(log_probs, axis=1)
    decoded: list[str] = []
    prev_id = -1
    for raw_id in best_ids.tolist():
        token_id = int(raw_id)
        if token_id != prev_id and token_id != blank_id and token_id not in special_token_ids:
            symbol = id_to_token.get(token_id)
            if symbol:
                decoded.append(symbol)
        prev_id = token_id
    return decoded


def align_phones_nw(
    canonical: list[str],
    decoded: list[str],
) -> tuple[list[tuple[EditOp, str]], bool]:
    n = len(canonical)
    m = len(decoded)
    if n == 0:
        return [], m > 0
    if m == 0:
        return [(EditOp.DELETION, "") for _ in canonical], False

    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1, dtype=np.int32)
    dp[0, :] = np.arange(m + 1, dtype=np.int32)

    for i in range(1, n + 1):
        c_sym = canonical[i - 1]
        for j in range(1, m + 1):
            cost = 0 if c_sym == decoded[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j - 1] + cost,
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
            )

    aligned: list[tuple[EditOp, str]] = [(EditOp.MATCH, "")] * n
    has_insertion = False
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if canonical[i - 1] == decoded[j - 1] else 1
            if dp[i, j] == dp[i - 1, j - 1] + cost:
                op = EditOp.MATCH if cost == 0 else EditOp.SUBSTITUTION
                aligned[i - 1] = (op, decoded[j - 1])
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            aligned[i - 1] = (EditOp.DELETION, "")
            i -= 1
            continue
        has_insertion = True
        j -= 1
    return aligned, has_insertion


def compute_npvi_vowel(vowel_durations: list[float]) -> float | None:
    valid = [d for d in vowel_durations if math.isfinite(d) and d > 0.0]
    if len(valid) < PRONUNCIATION_LIMITS.min_npvi_vowels:
        return None
    terms: list[float] = []
    for k in range(len(valid) - 1):
        mean_pair = (valid[k] + valid[k + 1]) / 2.0
        if mean_pair > 0.0:
            terms.append(abs(valid[k] - valid[k + 1]) / mean_pair)
    if not terms:
        return None
    return round(100.0 * sum(terms) / len(terms), 2)


def _summarize_word_edit_op(phone_ops: list[EditOp], has_insertion: bool) -> EditOp:
    if not phone_ops:
        return EditOp.INSERTION if has_insertion else EditOp.MATCH
    if all(op == EditOp.DELETION for op in phone_ops):
        return EditOp.DELETION
    if any(op in (EditOp.SUBSTITUTION, EditOp.DELETION) for op in phone_ops):
        return EditOp.SUBSTITUTION
    if has_insertion:
        return EditOp.INSERTION
    return EditOp.MATCH


def _score_single_accent(
    log_probs: NDArray[np.float32],
    canonical: CanonicalPronunciation,
    id_to_token: dict[int, str],
    audio_duration: float,
    speech_duration: float,
    blank_id: int,
    special_token_ids: frozenset[int],
    model_name: str,
    normalize_by_occ: bool = True,
) -> tuple[PronunciationAnalysis, float]:
    num_frames = log_probs.shape[0]
    frame_sec = (
        audio_duration / num_frames
        if num_frames > 0 and audio_duration > 0.0
        else PRONUNCIATION_LIMITS.ctc_stride_seconds
    )

    flat_phones: list[CanonicalPhone] = []
    phone_word_ids: list[int] = []
    for word in canonical.words:
        for phone in word.phones:
            flat_phones.append(phone)
            phone_word_ids.append(word.word_index)

    token_ids = [p.token_id for p in flat_phones]
    raw_spans = ctc_viterbi_align(log_probs, token_ids, blank_id=blank_id)
    expanded_spans = _expand_phone_spans(raw_spans, phone_word_ids, num_frames)
    gop_scores, _ = compute_gop_sf(
        log_probs,
        token_ids,
        viterbi_spans=raw_spans,
        blank_id=blank_id,
        special_token_ids=special_token_ids,
        normalize_by_occ=normalize_by_occ,
    )

    word_scores: list[WordScore] = []
    vowel_durations: list[float] = []
    all_phone_gops: list[float] = []
    cursor = 0
    prev_word_end = 0.0

    for word in canonical.words:
        phone_count = len(word.phones)
        if phone_count == 0:
            word_scores.append(
                WordScore(
                    word_index=word.word_index,
                    word=word.word,
                    offset=round(prev_word_end, 3),
                    duration=0.0,
                    gop_mean=0.0,
                    expected_ipa="",
                    spoken_ipa="",
                    edit_op=EditOp.MATCH,
                    phonemes=(),
                )
            )
            continue

        word_start_f = expanded_spans[cursor][0]
        word_end_f = expanded_spans[cursor + phone_count - 1][1]
        word_decoded = greedy_decode_phones(
            log_probs[word_start_f:word_end_f],
            id_to_token,
            blank_id=blank_id,
            special_token_ids=special_token_ids,
        )
        word_symbols = [p.symbol for p in word.phones]
        word_nw, has_insertion = align_phones_nw(word_symbols, word_decoded)

        built_phones: list[PhoneScore] = []
        word_gops: list[float] = []
        word_ops: list[EditOp] = []
        for local_idx in range(phone_count):
            global_idx = cursor + local_idx
            phone = flat_phones[global_idx]
            start_f, end_f = expanded_spans[global_idx]
            offset = round(start_f * frame_sec, 3)
            duration = round(max(0.0, (end_f - start_f) * frame_sec), 3)
            gop_val = round(gop_scores[global_idx], 4)
            edit_op, spoken_sym = word_nw[local_idx]
            if phone.is_vowel and duration > 0.0 and edit_op != EditOp.DELETION:
                vowel_durations.append(duration)
            word_gops.append(gop_val)
            all_phone_gops.append(gop_val)
            word_ops.append(edit_op)
            built_phones.append(
                PhoneScore(
                    symbol=phone.symbol,
                    expected_ipa=phone.symbol,
                    spoken_ipa=spoken_sym,
                    gop=gop_val,
                    edit_op=edit_op,
                    is_vowel=phone.is_vowel,
                    offset=offset,
                    duration=duration,
                )
            )
        cursor += phone_count

        word_offset = built_phones[0].offset
        word_end = built_phones[-1].offset + built_phones[-1].duration
        prev_word_end = word_end
        spoken_word_ipa = (
            "".join(word_decoded) if has_insertion else "".join(p.spoken_ipa for p in built_phones)
        )
        word_scores.append(
            WordScore(
                word_index=word.word_index,
                word=word.word,
                offset=round(word_offset, 3),
                duration=round(max(0.0, word_end - word_offset), 3),
                gop_mean=round(float(np.mean(word_gops)), 4),
                expected_ipa=word.expected_ipa,
                spoken_ipa=spoken_word_ipa,
                edit_op=_summarize_word_edit_op(word_ops, has_insertion),
                phonemes=tuple(built_phones),
            )
        )

    gop_mean = round(float(np.mean(all_phone_gops)), 4) if all_phone_gops else 0.0
    gop_std = round(float(np.std(all_phone_gops)), 4) if all_phone_gops else 0.0
    npvi_vowel = compute_npvi_vowel(vowel_durations)

    analysis = PronunciationAnalysis(
        model_name=model_name,
        accent_matched=canonical.accent,
        audio_duration=round(audio_duration, 3),
        speech_duration=round(speech_duration, 3),
        gop_mean=gop_mean,
        gop_std=gop_std,
        npvi_vowel=npvi_vowel,
        words=tuple(word_scores),
    )
    return analysis, gop_mean


def score_pronunciation(
    log_probs: NDArray[np.float32],
    candidates: list[CanonicalPronunciation],
    id_to_token: dict[int, str],
    audio_duration: float,
    speech_duration: float,
    blank_id: int = 0,
    special_token_ids: frozenset[int] = frozenset({0}),
    model_name: str = PRONUNCIATION_LIMITS.default_model_name,
    normalize_by_occ: bool = True,
) -> PronunciationAnalysis:
    if not candidates:
        return PronunciationAnalysis(
            model_name=model_name,
            accent_matched=PRONUNCIATION_LIMITS.accents[0],
            audio_duration=round(audio_duration, 3),
            speech_duration=round(speech_duration, 3),
            gop_mean=0.0,
            gop_std=0.0,
            npvi_vowel=None,
            words=(),
        )

    best_analysis: PronunciationAnalysis | None = None
    best_score = -math.inf
    for candidate in candidates:
        analysis, score = _score_single_accent(
            log_probs=log_probs,
            canonical=candidate,
            id_to_token=id_to_token,
            audio_duration=audio_duration,
            speech_duration=speech_duration,
            blank_id=blank_id,
            special_token_ids=special_token_ids,
            model_name=model_name,
            normalize_by_occ=normalize_by_occ,
        )
        if best_analysis is None or score > best_score:
            best_analysis = analysis
            best_score = score

    assert best_analysis is not None
    return best_analysis
