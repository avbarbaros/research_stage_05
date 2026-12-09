"""Rule-based MathVerse scorer: cases taken from real testmini prompts and answers."""

import json

import pytest

from common.mathverse_scoring import (
    extract_mc, final_answer_span, free_form_equal, parse_choices, score_response,
)

QUERY = ("Please directly answer the question and provide the correct option letter, "
         "e.g., A, B, C, D.\nQuestion: As shown in the figure, in triangle ABC, it is known "
         "that angle A = 80.0, angle B = 60.0, point D is on AB and point E is on AC, DE "
         "parallel BC, then the size of angle CED is ()\nChoices:\nA:40°\nB:60°\nC:120°\nD:140°")
CHOICES = parse_choices(QUERY)


def test_parse_choices():
    assert CHOICES == {"A": "40°", "B": "60°", "C": "120°", "D": "140°"}
    assert parse_choices("According to the question shown in the image, ...") == {}


@pytest.mark.parametrize("response, letter", [
    ("D", "D"),
    ("D. 140°", "D"),
    ("<SUMMARY>s</SUMMARY><REASONING>r</REASONING><CONCLUSION>The answer is D: 140°</CONCLUSION>", "D"),
    ("<CONCLUSION>(C)</CONCLUSION>", "C"),
    ("<CONCLUSION>The measure of angle CED is 140°.</CONCLUSION>", "D"),   # content → letter
    ("<CONCLUSION>Angle C is 60°.</CONCLUSION>", "B"),                     # point name ≠ letter
    ("The final answer is $\\boxed{A}$", "A"),
    # long last line: neither point names nor its last number are trusted
    ("Since angle A = 80 and angle B = 60 the triangle ABC has angle C equal to something big", ""),
])
def test_extract_mc(response, letter):
    assert extract_mc(response, CHOICES) == letter


@pytest.mark.parametrize("pred, gt, ok", [
    ("The answer is 11.8 m.", "11.8", True),
    ("11.84", "11.8", True),                          # rounds to the ground truth
    ("12", "11.8", False),
    ("Area = 113.10 cm²", "Area $=113.1 \\mathrm{~cm}^{2}$", True),
    ("9\\pi", "Area $=9 \\pi \\mathrm{cm}^{2}$", True),
    ("28.27", "Area $=9 \\pi \\mathrm{cm}^{2}$", True),
    ("2√3", "2\\sqrt{3}", True),
    ("0.5", "\\frac{1}{2}", True),
    ("\\frac{\\sqrt{30}}{2}", "\\frac{\\sqrt{30}}{2}", True),
    ("2.74", "\\frac{\\sqrt{30}}{2}", True),
    ("315°T", "315^\\circT", True),
    ("315°", "315^\\circT", True),
    ("118°T", "118掳T", True),                         # mojibake degree sign in the dataset
    ("S 23.5° W", "S 23.5 ^\\circ W", True),
    ("N 23.5° W", "S 23.5 ^\\circ W", False),
    ("(2, -2)", "(2,-2)", True),
    ("(2, 2)", "(2,-2)", False),
    ("$s=5$", "$5=s$", True),
    ("even", "even", True),
    ("The function is even.", "even", True),
    ("odd", "even", False),
    ("Domain: [-4, 0), Range: (-3, 1]", "domain: [-4, 0) and range: (-3, 1]", True),
    ("Range: [-4, 0), Domain: (-3, 1]", "domain: [-4, 0) and range: (-3, 1]", False),
    ("decreasing on (-\\infty, 1) \\cup (3,4), increasing on (1,3) \\cup (4,\\infty)",
     "\\text { increasing on }(-\\infty, 1) \\cup(3,4) \\text {, decreasing on }(1,3) \\cup(4, \\infty)",
     False),
    ("y = -2x + 5", "y=-2 x+5", True),
    ("x^2 + y^2 = 49", "$x^{2}+y^{2}=49$", True),
])
def test_free_form_equal(pred, gt, ok):
    assert free_form_equal(pred, gt) is ok


@pytest.mark.parametrize("pred, gt, ok", [
    ("y = 0.75x - 4.5", "$y+3=\\frac{3}{4}(x-2)$", True),
    ("y = 0.75x - 4", "$y+3=\\frac{3}{4}(x-2)$", False),
    ("-x^2-2x+1", "f(x)=-(x+1)^2+2", True),
    ("y=|x-3|", "f(x)=|x-3|", True),
])
def test_free_form_symbolic(pred, gt, ok):
    pytest.importorskip("sympy")
    assert free_form_equal(pred, gt) is ok


def test_final_answer_span():
    assert final_answer_span("<CONCLUSION>\\boxed{4\\sqrt{6}}</CONCLUSION>") == ("4\\sqrt{6}", "boxed")
    assert final_answer_span("blah\nThe answer is 12.")[0] == "12."
    assert final_answer_span("") == ("", "empty")


def test_score_response():
    assert score_response("<CONCLUSION>D</CONCLUSION>", "D", "multi-choice", CHOICES)["correct"]
    r = score_response("I am not sure about the angles here at all, it could be many things",
                       "D", "multi-choice", CHOICES)
    assert r == {"correct": False, "pred": "", "parsed": False}
    assert score_response("\\boxed{4\\sqrt{6}}", "4\\sqrt{6}", "free-form")["correct"]


def test_runner_rescores_and_report(tmp_path):
    """Sample logs in lmms-eval's layout → runner scores → report tables."""
    from common.lmms_eval_runner import LmmsEvalRunner
    from common.report import write_e5_1_report

    out = tmp_path / "work" / "base" / "Qwen__Qwen2.5-VL-7B-Instruct"
    out.mkdir(parents=True)
    official = {}
    for v in ("vision_only", "text_lite"):
        task = f"mathverse_nojudge_{v}"
        rows = []
        for i, (resp, ans, qt) in enumerate([("D", "D", "multi-choice"), ("A", "D", "multi-choice"),
                                            ("11.8", "11.8", "free-form")]):
            rows.append({"doc_id": i, "target": ans, "filtered_resps": [resp],
                         "mathverse_rule_acc": {"answer": ans, "question_type": qt,
                                                "choices": CHOICES if qt == "multi-choice" else {},
                                                "subfield": "Angle", "pred": "", "correct": False}})
        (out / f"20260101_samples_{task}.jsonl").write_text("\n".join(map(json.dumps, rows)))
        official[task] = {"mathverse_rule_acc,none": 2 / 3}
    (out / "20260101_results.json").write_text(json.dumps({"results": official}))

    runner = LmmsEvalRunner(venv="/nonexistent", work_dir=str(tmp_path / "work"),
                            task_map={"MathVerse": "mathverse_nojudge"})
    scores = runner.parse_existing("base", ["MathVerse"])["MathVerse"]
    assert (scores["correct"], scores["total"]) == (4, 6)
    assert scores["lmms_eval_official"]["Overall"] == scores["Overall"] == 66.67
    assert list(scores["per_category"]) == ["mathverse_nojudge_text_lite", "mathverse_nojudge_vision_only"]
    assert scores["per_question_type"]["free-form"]["accuracy"] == 100.0

    audit = runner.write_mathverse_audit("base", "MathVerse", tmp_path / "audit.csv")
    assert len(audit.read_text().strip().splitlines()) == 7

    items = {"base": {"MathVerse": scores.pop("_items")}}
    report = write_e5_1_report({"base": {"MathVerse": scores}}, items, {"base": "Base"},
                               tmp_path / "report.md").read_text()
    assert "| Text Lite | 3 |" in report and "## MathVerse by question type" in report


def test_dataset_quirks():
    # 'Choice:' header with 'A. …' options, and the answer given as option content
    q = ("Question: Find the true bearing of point B from point A.\nChoice:\nA. 090^\\circ T\n"
         "B. 180^\\circ T\nC. 049^\\circ T\nD. 041^\\circ T")
    ch = parse_choices(q)
    assert ch["A"] == "090^\\circ T"
    assert score_response("A", "090^\\circ T", "multi-choice", ch)["correct"]
    assert not score_response("C", "090^\\circ T", "multi-choice", ch)["correct"]  # not the C of \circ
    tf = {"A": "True", "B": "False"}
    assert score_response("<CONCLUSION>B</CONCLUSION>", "False", "multi-choice", tf)["correct"]
    assert score_response("<CONCLUSION>False</CONCLUSION>", "False", "multi-choice", tf)["correct"]
    assert not score_response("<CONCLUSION>A</CONCLUSION>", "False", "multi-choice", tf)["correct"]
    # "Choose 2 answers"
    assert score_response("<CONCLUSION>C and D</CONCLUSION>", "C\nD", "multi-choice", CHOICES)["correct"]
    assert score_response("C\nD", "C\nD", "multi-choice", CHOICES)["correct"]
    assert not score_response("<CONCLUSION>C</CONCLUSION>", "C\nD", "multi-choice", CHOICES)["correct"]
    # Vision Only: options live in the image, content answer scored as free form
    assert score_response("The true bearing is 090°T", "090^\\circ T", "multi-choice", {})["correct"]


def test_multi_part_free_form():
    gt = "-4.9\n-4.9"
    assert score_response("-4.9\n-4.9", gt, "free-form")["correct"]
    assert score_response("<CONCLUSION>-4.9 and -4.9</CONCLUSION>", gt, "free-form")["correct"]
    assert not score_response("<CONCLUSION>-4.9</CONCLUSION>", gt, "free-form")["correct"]
    assert not score_response("-4.9\n4.9", gt, "free-form")["correct"]


def test_text_only_kept_separate_and_paired(tmp_path):
    """Text Only logs are not pooled into MathVerse; the report pairs them with Text Dominant."""
    from common.lmms_eval_runner import LmmsEvalRunner
    from common.report import write_e5_1_report

    out = tmp_path / "work" / "rl"
    out.mkdir(parents=True)
    # problems 1-4; with the diagram 1,2,3 correct, without it only 1
    for task, right in (("mathverse_nojudge_text_dominant", {1, 2, 3}),
                        ("mathverse_nojudge_text_only", {1})):
        rows = [{"doc_id": i - 1, "target": "D", "filtered_resps": ["D" if i in right else "A"],
                 "mathverse_rule_acc": {"answer": "D", "question_type": "multi-choice",
                                        "choices": CHOICES, "problem_index": str(i)}}
                for i in range(1, 5)]
        (out / f"20260101_samples_{task}.jsonl").write_text("\n".join(map(json.dumps, rows)))

    runner = LmmsEvalRunner(venv="/x", work_dir=str(tmp_path / "work"), task_map={
        "MathVerse": "mathverse_nojudge", "MathVerse_TextOnly": "mathverse_nojudge_text_only"})
    res = runner.parse_existing("rl", ["MathVerse", "MathVerse_TextOnly"])
    assert res["MathVerse"]["total"] == 4 and res["MathVerse"]["Overall"] == 75.0
    assert res["MathVerse_TextOnly"]["total"] == 4 and res["MathVerse_TextOnly"]["Overall"] == 25.0

    items = {"rl": {b: res[b].pop("_items") for b in res}}
    report = write_e5_1_report({"rl": res}, items, {"rl": "RL"}, tmp_path / "r.md").read_text()
    assert "| `rl` | 75.0 | 25.0 | +50.0 | 2 | 0 | 4 |" in report


def test_noimage_shortcut_check(tmp_path):
    """No-image logs stay out of MathVerse; the report pairs them with Vision Dominant by
    problem, split into GeoQA and other sources, with item sources saved per model."""
    import importlib.util
    from pathlib import Path

    from common.lmms_eval_runner import LmmsEvalRunner
    from common.report import write_e5_1_report

    utils_path = Path(__file__).parents[1] / "lmms_eval_tasks/mathverse_nojudge/utils.py"
    spec = importlib.util.spec_from_file_location("mv_utils", utils_path)
    mv_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mv_utils)
    assert mv_utils.mathverse_doc_to_no_visual({"image": object()}) == []

    out = tmp_path / "work" / "rl"
    out.mkdir(parents=True)
    sources = {1: "GeoQA", 2: "GeoQA", 3: "Geometry3K", 4: "Geometry3K"}
    # with the image 1-4 correct; without it the GeoQA problems 1 and 2 still correct
    for task, right in (("mathverse_nojudge_vision_dominant", {1, 2, 3, 4}),
                        ("mathverse_nojudge_vision_dominant_noimg", {1, 2})):
        rows = [{"doc_id": i - 1, "target": "D", "filtered_resps": ["D" if i in right else "A"],
                 "mathverse_rule_acc": {"answer": "D", "question_type": "multi-choice",
                                        "choices": CHOICES, "problem_index": str(i),
                                        "source": sources[i]}}
                for i in range(1, 5)]
        (out / f"20260101_samples_{task}.jsonl").write_text("\n".join(map(json.dumps, rows)))

    runner = LmmsEvalRunner(venv="/x", work_dir=str(tmp_path / "work"), task_map={
        "MathVerse": "mathverse_nojudge", "MathVerse_TextOnly": "mathverse_nojudge_text_only",
        "MathVerse_NoImage": "mathverse_nojudge_vision_dominant_noimg"})
    res = runner.parse_existing("rl", ["MathVerse", "MathVerse_NoImage"])
    assert (res["MathVerse"]["total"], res["MathVerse"]["Overall"]) == (4, 100.0)
    assert (res["MathVerse_NoImage"]["total"], res["MathVerse_NoImage"]["Overall"]) == (4, 50.0)
    assert res["MathVerse"]["per_source"]["GeoQA"]["total"] == 2

    items = {"rl": {b: res[b].pop("_items") for b in res}}
    meta = {"rl": {b: res[b].pop("_item_source") for b in res}}
    report = write_e5_1_report({"rl": res}, items, {"rl": "RL"}, tmp_path / "r.md",
                               item_meta=meta).read_text()
    assert "## MathVerse shortcut check (E5.4)" in report
    assert "| `rl` | all | 100.0 | 50.0 | 14.3 | +50.0 | 2 | 0 | 4 |" in report
    assert "| `rl` | GeoQA | 100.0 | 100.0 | 24.9 | +0.0 | 0 | 0 | 2 |" in report
    assert "| `rl` | other | 100.0 | 0.0 | 10.8 | +100.0 | 2 | 0 | 2 |" in report
