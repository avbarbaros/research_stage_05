"""Rule-based MathVerse scoring — no LLM judge.

MathVerse (and lmms-eval's stock task) extracts and judges answers with GPT-4(o).
This module replaces that with deterministic rules so results are reproducible
and need no outside model:

  1. Take the final-answer span of the response (<CONCLUSION>, last \\boxed{},
     "answer is …", else the last non-empty line).
  2. Multiple choice: an explicit letter wins; otherwise the span's value is
     matched against the option contents parsed from the prompt ("60°" → B).
  3. Free form: equal if the values agree numerically (LaTeX fractions, roots,
     π, units and degree signs handled), if the two answers have the same shape
     and numbers ("S 23.5° W", "(2,-2)", "[-4, 0)"), or, when sympy is
     installed, if two expressions/equations are algebraically equivalent.

Standard library only (sympy optional): it is imported both by our re-scorer
and by the custom lmms-eval task, whose venv lacks this project's deps.
"""

from __future__ import annotations

import math
import re

from common.scoring_logic import extract_choice_letter

# Explicit letter signals (the first three patterns of extract_choice_letter).
_STRONG_LETTER = (
    r"^\(?([A-H])\)?(?=[\s.:,)]|$)",
    r"[Aa]nswer(?: is)?[:\s]*\(?([A-H])\)?(?=[\s.:,)]|$)",
    r"\(([A-H])\)",
)


# ---------------------------------------------------------------------------
# Final-answer span
# ---------------------------------------------------------------------------

def final_answer_span(response: str) -> tuple[str, str]:
    """Return (span, source), source ∈ conclusion|boxed|answer_is|last_line|empty."""
    text = (response or "").strip()
    m = re.search(r"<CONCLUSION>\s*(.*?)\s*(?:</CONCLUSION>|$)", text, re.DOTALL)
    if m and m.group(1).strip():
        inner = m.group(1).strip()
        boxed = _last_boxed(inner)
        return (boxed, "boxed") if boxed else (inner, "conclusion")
    boxed = _last_boxed(text)
    if boxed:
        return boxed, "boxed"
    hits = list(re.finditer(r"(?:final answer|answer)\s*(?:is|:)\s*:?\s*(.+)", text, re.IGNORECASE))
    if hits:
        return hits[-1].group(1).strip(), "answer_is"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return (lines[-1], "last_line") if lines else ("", "empty")


def _last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    content = _braced(text, idx + len("\\boxed"))
    return content.strip() if content is not None else ""


def _braced(text: str, start: int) -> str | None:
    """Content of the {...} group opening at text[start], or None."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    return None


# ---------------------------------------------------------------------------
# Normalisation and numeric evaluation
# ---------------------------------------------------------------------------

_UNITS = (r"(?:square\s+)?(?:km|cm|mm|m|metres?|meters?|centimetres?|centimeters?|"
          r"millimetres?|millimeters?|kilometres?|kilometers?|units?|degrees?|sq)")


def normalize(s: str) -> str:
    """Canonical text form: no $, spacing commands, units or degree signs; lowercase."""
    s = str(s)
    s = s.replace("掳", "°").replace("−", "-").replace("–", "-").replace("×", "\\times")
    s = re.sub(r"\\[\[\]()]", "", s)                       # \[ \] \( \)
    s = s.replace("$", "")
    s = re.sub(r"\\(?:text|mathrm|textbf|mbox|operatorname)\s*\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\\(?:left|right|displaystyle|!|,|;|:|quad|qquad)", " ", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\leq", "<=").replace("\\le ", "<= ").replace("≤", "<=")
    s = s.replace("\\geq", ">=").replace("\\ge ", ">= ").replace("≥", ">=")
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|°|\\circ|\\degree", "", s)
    s = re.sub(r"(?:(?<=[\d}.])|(?<=\\pi)|(?<=π))\s*~?\s*" + _UNITS + r"(?![a-z])\s*(?:\^\s*\{?[23]\}?|²|³)?", "", s,
               flags=re.IGNORECASE)
    s = re.sub(r"√\s*\{", r"\\sqrt{", s)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?|[a-z])", r"\\sqrt{\1}", s)
    s = re.sub(r"\s+", "", s).lower()
    return s.rstrip(".")


def _expand_latex(s: str) -> str:
    r"""Rewrite \frac{a}{b} and \sqrt{a} (nested) into plain (a)/(b), sqrt(a)."""
    out, i = [], 0
    while i < len(s):
        if s.startswith("\\frac", i):
            j = i + len("\\frac")
            num = _braced(s, j)
            if num is not None:
                den = _braced(s, j + len(num) + 2)
                if den is not None:
                    out.append(f"(({_expand_latex(num)})/({_expand_latex(den)}))")
                    i = j + len(num) + len(den) + 4
                    continue
        if s.startswith("\\sqrt", i):
            j = i + len("\\sqrt")
            arg = _braced(s, j)
            if arg is not None:
                out.append(f"sqrt({_expand_latex(arg)})")
                i = j + len(arg) + 2
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def to_number(s: str) -> float | None:
    """Numeric value of a normalised constant expression (e.g. 4\\sqrt{3}, 9\\pi), else None."""
    e = _expand_latex(s)
    e = e.replace("\\pi", "P").replace("π", "P").replace("pi", "P")
    e = e.replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
    e = e.replace("sqrt", "S").replace("{", "(").replace("}", ")").replace(",", "")
    if not e or not re.fullmatch(r"[\d.+\-*/()SP]+", e) or not re.search(r"[\dP]", e):
        return None
    e = re.sub(r"(?<=[\dP)])(?=[(SP])", "*", e)   # implicit multiplication: 4S(3), 9P, 2(…)
    e = re.sub(r"(?<=[P)])(?=[\d.])", "*", e)
    try:
        val = eval(e, {"__builtins__": {}}, {"S": math.sqrt, "P": math.pi})  # charset checked above
        return float(val)
    except Exception:
        return None


def _decimals(s: str) -> int | None:
    m = re.fullmatch(r"-?\d+(?:\.(\d+))?", s)
    return len(m.group(1) or "") if m else None


def numbers_match(pred: float, gt: float, gt_text: str = "") -> bool:
    """Equal within 0.1% relative, or equal once pred is rounded like the ground truth."""
    if math.isclose(pred, gt, rel_tol=1e-3, abs_tol=1e-6):
        return True
    d = _decimals(gt_text)
    return d is not None and round(pred, d) == round(gt, d)


def _value_side(s: str) -> str:
    """'area=113.1' → '113.1', '5=s' → '5'; keeps real equations ('y=-2x+5')."""
    parts = s.split("=")
    if len(parts) == 2:
        lhs, rhs = parts
        if to_number(rhs) is not None and to_number(lhs) is None:
            return rhs
        if to_number(lhs) is not None and to_number(rhs) is None:
            return lhs
    return s


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _shape(s: str) -> tuple[str, list[str]]:
    return _NUM_RE.sub("#", s), _NUM_RE.findall(s)


def _same_shape(pred: str, gt: str) -> bool:
    """Same text once numbers are masked, and the numbers agree pairwise."""
    (tp, np_), (tg, ng) = _shape(pred), _shape(gt)
    if tp != tg or len(np_) != len(ng):
        return False
    return all(numbers_match(float(a), float(b), b) for a, b in zip(np_, ng))


_INTERVAL_RE = re.compile(r"[\[(][^\[\]()]*,[^\[\]()]*[\])]")
_LABEL_RE = re.compile(r"domain|range|increasing|decreasing|constant|maximum|minimum")


def _same_intervals(pred: str, gt: str) -> bool:
    """Intervals/points in the same order under the same labels, wording aside:
    'Domain: [-4, 0), Range: (-3, 1]' ≡ 'domain: [-4, 0) and range: (-3, 1]'."""
    ig, ip = _INTERVAL_RE.findall(gt), _INTERVAL_RE.findall(pred)
    if not ig or len(ig) != len(ip) or _LABEL_RE.findall(gt) != _LABEL_RE.findall(pred):
        return False
    return all(_same_shape(a, b) for a, b in zip(ip, ig))


# ---------------------------------------------------------------------------
# Optional symbolic equivalence
# ---------------------------------------------------------------------------

def _sympy_equivalent(pred: str, gt: str) -> bool:
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations, implicit_multiplication_application,
            convert_xor,
        )
    except Exception:
        return False

    tr = standard_transformations + (implicit_multiplication_application, convert_xor)

    def expr(side: str):
        e = _expand_latex(side).replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
        e = e.replace("{", "(").replace("}", ")")
        if "\\" in e or not re.fullmatch(r"[\w\d.+\-*/()^| ]+", e):
            raise ValueError(side)
        e = re.sub(r"\|([^|]+)\|", r"Abs(\1)", e)
        return parse_expr(e, transformations=tr)

    def as_zero_form(s: str):
        s = re.sub(r"^[a-z]\([a-z]\)=", "y=", s)  # f(x)=… ≡ y=…
        parts = s.split("=")
        if len(parts) == 1:
            return expr(s), False
        if len(parts) == 2:
            return expr(parts[0]) - expr(parts[1]), True
        raise ValueError(s)

    try:
        p, p_eq = as_zero_form(pred)
        g, g_eq = as_zero_form(gt)
        if p_eq != g_eq:
            if g_eq and not p_eq:  # "y=-2x+5" vs "-2x+5": compare the right-hand sides
                g = expr(gt.split("=")[1])
            else:
                return False
            p_eq = g_eq = False
        if not p_eq:
            return sympy.simplify(p - g) == 0
        ratio = sympy.simplify(p / g)  # equations: equal up to a non-zero constant factor
        return ratio.is_number and ratio != 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def parse_choices(query: str) -> dict[str, str]:
    """Option letter → content from the prompt's 'Choices:' block (empty for image-only
    options). A few items head it 'Choice:' and use 'A. …' instead of 'A:…'."""
    block = re.split(r"\bChoices?\s*:", query, maxsplit=1)
    if len(block) < 2:
        return {}
    choices = {}
    for line in block[1].splitlines():
        m = re.match(r"\s*\(?([A-H])\)?\s*[:：.]\s*(.+)", line)
        if m:
            choices[m.group(1)] = m.group(2).strip()
    return choices


def _choice_by_content(span: str, choices: dict[str, str], trusted: bool) -> str:
    """Letter whose option content the span states. In an untrusted span (a bare last
    line) only a span that is itself a value counts, not its last number."""
    if not choices:
        return ""
    norm = normalize(span)
    value = to_number(_value_side(norm))
    if value is None and trusted:
        nums = _NUM_RE.findall(norm)
        value = float(nums[-1]) if nums else None
    hits = set()
    for letter, content in choices.items():
        c = normalize(content)
        cv = to_number(_value_side(c))
        if value is not None and cv is not None:
            if math.isclose(value, cv, rel_tol=1e-3, abs_tol=1e-6):
                hits.add(letter)
        elif c and (c == norm or (len(c) >= 3 and c in norm)):
            hits.add(letter)
    return hits.pop() if len(hits) == 1 else ""


def extract_mc(response: str, choices: dict[str, str]) -> str:
    """Option letter for a multiple-choice response, or '' if none can be found."""
    span, source = final_answer_span(response)
    for pattern in _STRONG_LETTER:
        hit = re.search(pattern, span)
        if hit:
            return hit.group(1)
    trusted = source != "last_line" or len(span) <= 40
    by_content = _choice_by_content(span, choices, trusted)
    if by_content:
        return by_content
    # A bare capital can also be a point name ("angle C"), so only trust it in a short span
    if trusted:
        return extract_choice_letter(span)
    return ""


def free_form_equal(pred: str, gt: str) -> bool:
    gt_parts = [x for x in str(gt).splitlines() if x.strip()]
    if len(gt_parts) > 1:  # multi-part answer ("-4.9\n-4.9"): match part by part, in order
        pred_parts = [x for x in re.split(r"\n|;|,\s|\band\b", pred) if x.strip()]
        return len(pred_parts) == len(gt_parts) and all(
            free_form_equal(a, b) for a, b in zip(pred_parts, gt_parts))
    p, g = normalize(pred), normalize(gt)
    if not p or not g:
        return False
    if p == g:
        return True
    pv, gv = _value_side(p), _value_side(g)
    pn, gn = to_number(pv), to_number(gv)
    if pn is None:  # "the distance is 11.8" — use its number if it states only one
        nums = _NUM_RE.findall(pv)
        pn = float(nums[0]) if nums and len(set(nums)) == 1 else None
    if gn is not None:
        return pn is not None and numbers_match(pn, gn, gv)
    # True bearings: "315t" ≡ "315" when the ground truth is a bare bearing
    if re.fullmatch(r"-?\d+(?:\.\d+)?t", gv) and pn is not None:
        return numbers_match(pn, float(gv[:-1]), gv[:-1])
    if _same_shape(pv, gv) or _same_shape(p, g):
        return True
    if re.fullmatch(r"[a-z]+", gv):  # one-word answers ("even"); spaces are gone after normalize
        return re.fullmatch(r"(?:thefunctionis|thegraphis|itis|f\(x\)is|fis)?" + gv
                            + r"(?:function)?", pv) is not None
    if _same_intervals(p, g):
        return True
    return _sympy_equivalent(pv, gv)


def gt_letters(answer: str, choices: dict[str, str]) -> set[str]:
    """Correct option letter(s). Usually one letter; a few items list two ("C\nD"),
    and a few give the option's content instead ("False", "090^\circ T")."""
    a = str(answer).strip()
    if re.fullmatch(r"[A-H](?:[\s,;/]+[A-H])*", a):
        return set(re.findall(r"[A-H]", a))
    by_content = {k for k, v in choices.items() if normalize(v) == normalize(a)}
    return by_content if len(by_content) == 1 else set()


def score_response(response: str, answer: str, question_type: str,
                   choices: dict[str, str] | None = None) -> dict:
    """Score one MathVerse response. Returns {correct, pred, parsed}."""
    if question_type == "multi-choice":
        choices = choices or {}
        gold = gt_letters(answer, choices)
        if len(gold) > 1:  # "Choose 2 answers": every letter named in the answer span
            span, source = final_answer_span(response)
            if source == "last_line" and len(response.strip()) <= 40:
                span = response  # "C\nD" spans lines
            pred_set = set(re.findall(r"\b([A-H])\b", span))
            pred = ",".join(sorted(pred_set))
            return {"correct": pred_set == gold, "pred": pred, "parsed": bool(pred_set)}
        pred = extract_mc(response, choices)
        if not gold:  # content answer whose option could not be identified
            span, _ = final_answer_span(response)
            return {"correct": free_form_equal(span, answer), "pred": pred or span,
                    "parsed": bool(pred or span)}
        return {"correct": pred in gold, "pred": pred, "parsed": bool(pred)}
    span, source = final_answer_span(response)
    if "\n" in str(answer).strip() and source == "last_line" and len(response.strip()) <= 80:
        span = response.strip()  # multi-part answer written one part per line
    return {"correct": free_form_equal(span, str(answer)), "pred": span, "parsed": bool(span)}
