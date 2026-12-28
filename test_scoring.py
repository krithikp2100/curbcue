"""Checks of the scoring rule: CAUTION or VIEW BLOCKED must come before the photo at the curb line. Run: python test_scoring.py"""
from estimate import curb_line, first_warning

rows = [dict(is_curb_line=x) for x in ("no", "", "Yes")]
assert curb_line(rows) == 2 and curb_line(rows[:2]) is None and curb_line([{}]) is None
print("ok  finds the marked photo")
assert first_warning(["APPROACHING", "CAUTION", "CAUTION"], 2) == 1
assert first_warning(["CAUTION", "", "CAUTION"], 2) == 0
assert first_warning(["APPROACHING", "VIEW BLOCKED", "CAUTION"], 2) == 1
print("ok  CAUTION or VIEW BLOCKED before the line passes")
assert first_warning(["APPROACHING", "NOT SURE", "CAUTION"], 2) is None
print("ok  a warning only at the line, or another label, does not pass")
