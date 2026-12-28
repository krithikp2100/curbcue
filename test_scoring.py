"""Checks of the measured distances that estimates are compared with. Run: python test_scoring.py"""
from estimate import curb_line, measured

rows = [dict(is_curb_line=x, distance_from_first_m=d) for x, d in (("no", "0"), ("", "2.5"), ("Yes", "4"))]
assert curb_line(rows) == 2 and curb_line(rows[:2]) is None and curb_line([{}]) is None
print("ok  finds the marked photo")
assert measured(rows) == [4., 1.5, 0.] and measured(rows[:2]) == [None, None]
print("ok  measures the distance from each photo to the marked one")
