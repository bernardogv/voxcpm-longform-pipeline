"""Digit -> spoken-word normalization for QA transcript matching.

Longform scripts spell numbers as words ("twenty twenty-six"); Whisper transcribes
digits ("2026"). Expanding digits on the ASR side before word-alignment removes the
recurring false mismatch that shows up in every episode's transcript-match score.
Lives next to qa_one.py / audio_qa.py on spark (flat layout) and is imported by both.
"""
import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def _two(n):
    return _ONES[n] if n < 20 else _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])


def _words(n):
    if n < 100:
        return _two(n)
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _two(n % 100))
    if n < 10000:  # year-style, matching how the scripts spell them
        hi, lo = divmod(n, 100)
        if lo == 0:
            return _ONES[hi // 10] + " thousand" if hi % 10 == 0 else _two(hi) + " hundred"
        return _two(hi) + " " + ("oh " + _ONES[lo] if lo < 10 else _two(lo))
    # ponytail: 5+ digits read digit-by-digit; enough for fuzzy word-alignment
    return " ".join(_ONES[int(d)] for d in str(n))


def expand_digits(text):
    """Expand digits/symbols in ASR text to the words a longform script would use."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text)            # 3,000 -> 3000
    text = re.sub(r"\$(\d+)", r"\1 dollars", text)        # $5 -> "five dollars" order
    text = text.replace("%", " percent ").replace("$", " dollars ")
    return re.sub(r"\d+", lambda m: " " + _words(int(m.group())) + " ", text)


if __name__ == "__main__":
    w = lambda t: expand_digits(t).split()
    assert w("2026") == ["twenty", "twenty", "six"]
    assert w("1984") == ["nineteen", "eighty", "four"]
    assert w("2000") == ["two", "thousand"]
    assert w("1900") == ["nineteen", "hundred"]
    assert w("2005") == ["twenty", "oh", "five"]
    assert w("3,000 miles") == ["three", "thousand", "miles"]
    assert w("80%") == ["eighty", "percent"]
    assert w("$5") == ["five", "dollars"]
    assert w("370") == ["three", "hundred", "seventy"]
    assert w("no digits here") == ["no", "digits", "here"]
    print("qa_text self-check OK")
