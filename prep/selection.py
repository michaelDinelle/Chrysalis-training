import bisect
from urllib.parse import urlparse
import numpy as np


def best_fit(lengths, width):
    """Best-fit decreasing: item lengths (each <= width) into bins of `width`, each item into the fullest bin it fits.
    Returns a list of bins, each a list of item indices. Bins are grouped by free space (at most width + 1 kinds), so a
    placement is a bisect over those kinds."""
    free, by_free, bins = (
        [],
        {},
        [],
    )  # free: sorted distinct free spaces that have bins; by_free: space -> bin ids
    for i in np.argsort(-np.asarray(lengths), kind="stable"):
        n = int(lengths[i])
        j = bisect.bisect_left(free, n)
        if j < len(free):
            space = free[j]
            b = by_free[space].pop()
            if not by_free[space]:
                del by_free[space]
                free.pop(j)
        else:
            space, b = width, len(bins)
            bins.append([])
        bins[b].append(i)
        left = space - n
        if left > 0:
            if left not in by_free:
                bisect.insort(free, left)
                by_free[left] = []
            by_free[left].append(b)
    return bins


def pieces(tok, texts, urls, source, width, meta):
    """Each document as token-id arrays of at most width: [<|bos|>, (metadata), document], split if longer, each piece
    behind the same header: chrysalis/data.py starts a document at every <|bos|>, so a piece best_fit places after
    another document never attends to it. The metadata is the source and the url's domain between <|reserved_0|> and
    <|reserved_1|> (MeCo, arXiv 2501.01956)."""
    flat, lens = tok.encode_np(texts)  # <|bos|> before each document; lengths include it
    if meta:
        tags, tag_lens = tok.encode_np([f"{source} {urlparse(u).netloc if u else ''}".strip() for u in urls])
        tag_at = np.concatenate([[0], np.cumsum(tag_lens)])
    out, at = [], 0
    for k, n in enumerate(lens):
        ids = flat[at : at + n]
        at += n
        head = ids[:1]
        if meta:  # 3, 4: <|reserved_0|>, <|reserved_1|>; the tag without its own <|bos|>
            head = np.concatenate([head, [3], tags[tag_at[k] + 1 : tag_at[k + 1]], [4]]).astype(np.uint16)
        body, step = ids[1:], width - len(head)
        out.extend(np.concatenate([head, body[s : s + step]]) for s in range(0, max(1, len(body)), step))
    return out


# Procedural pre-pretraining's tokens: the 24 ids no text holds, <|reserved_2|> to <|reserved_12|> (0-4 are <|bos|>,
# <|eos|>, <|pad|> and the metadata brackets) and the 13 bytes UTF-8 never uses (0xC0, 0xC1, 0xF5-0xFF). Too few for a
# token per bracket (the papers have 128), so a bracket is two tokens, as each of Yamaguchi et al.'s integers is: open
# or close with its type's high octal digit (16 ids), then the type's low digit (8 ids).
DYCK_IDS = np.array([*range(5, 16), 140, 141, *range(193, 204)])
