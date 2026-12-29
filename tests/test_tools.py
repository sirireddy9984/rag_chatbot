import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import calculator, run_tool


def test_basic_math():
    assert calculator("(120 + 80) * 3") == "600"
    assert calculator("10 / 4") == "2.5"
    assert calculator("0.1 + 0.2") == "0.3"
    assert calculator("-5 + 2") == "-3"


def test_divide_by_zero():
    assert calculator("5 / 0").startswith("Error")


def test_rejects_code():
    assert calculator("__import__('os').getcwd()").startswith("Error")
    assert calculator("9 ** 9 ** 9").startswith("Error")
    assert calculator("True + 1").startswith("Error")


def test_bad_tool_requests():
    assert run_tool("send_email", {}).startswith("Error")
    assert run_tool("calculator", {"wrong": "1+1"}).startswith("Error")
    assert calculator("two plus two").startswith("Error")
