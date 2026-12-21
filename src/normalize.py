"""Remove surface cues that differ between the training data and the test set.

Training data: 14% of LLM-refined texts carry markdown (**bold**, # headings), and
40% of human texts are cut mid-sentence while LLM-generated texts almost always end
cleanly. The Phase 1 test has almost no markdown and mostly clean endings, so a model
that learned these cues misreads it. normalize() strips both cues, so the classifier
has to rely on the wording itself. It processes one text at a time and uses no
test statistics.
"""
import re

END = ".!?。！？…؟"
CLOSE = "\"'”’»)]」』"


def strip_markdown(s):
    s = s.replace("**", "").replace("__", "")
    s = re.sub(r"(^|\s)#{1,6}\s+", r"\1", s)  # inline or line-start headings
    return s


def trim_to_sentence(s, min_keep=0.5):
    """Cut at the last sentence end, if that keeps at least min_keep of the text."""
    t = s.rstrip()
    if t[-1:] in END or (t[-1:] in CLOSE and t[-2:-1] in END):
        return t
    best = -1
    for m in re.finditer(r"[" + re.escape(END) + r"][" + re.escape(CLOSE) + r"]*", t):
        best = m.end()
    if best >= min_keep * len(t):
        return t[:best]
    return t


def normalize(s):
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"[ \t]{2,}", " ", strip_markdown(s)).strip()
    return trim_to_sentence(s)
