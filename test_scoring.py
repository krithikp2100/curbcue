"""Checks of the scoring rule: CAUTION must come before the photo at the curb line. Run: python test_scoring.py"""
from estimate import curb_line, first_caution

rows = [dict(is_curb_line=x) for x in ("no", "", "Yes")]
assert curb_line(rows) == 2 and curb_line(rows[:2]) is None and curb_line([{}]) is None
print("ok  finds the marked photo")
assert first_caution(["APPROACHING", "CAUTION", "CAUTION"], 2) == 1
assert first_caution(["CAUTION", "", "CAUTION"], 2) == 0
print("ok  CAUTION before the line passes")
assert first_caution(["APPROACHING", "VIEW BLOCKED", "CAUTION"], 2) is None
print("ok  CAUTION only at the line, or VIEW BLOCKED, does not pass")
