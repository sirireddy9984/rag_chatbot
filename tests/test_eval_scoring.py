import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))

from run_eval import is_correct


def test_matches_whole_words_and_numbers():
    assert is_correct("It cost $1,060.", "1060")
    assert is_correct("The manager is Priya.", "Priya")
    assert is_correct("I don’t know based on the documents.", "don't know")


def test_rejects_wrong_or_partial_numbers():
    assert not is_correct("It cost 10600 dollars.", "1060")
    assert not is_correct("The work day starts at 17:00.", "7")
    assert not is_correct("About 7.5 hours", "7")
