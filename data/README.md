# Data

## `itc2007/` — original benchmark (input)

ITC-2007 Track 3, Curriculum-Based Course Timetabling: 21 real instances (`comp01.ctt` to `comp21.ctt`) from the University of Udine, Italy.

- Reference: L. Di Gaspero, B. McCollum, A. Schaerf, *The Second International Timetabling Competition (ITC-2007): Curriculum-based Course Timetabling (Track 3)*, Technical Report, 2007.
- Files downloaded from the public mirror <https://github.com/Docheinstein/itc2007-cct/tree/master/datasets>.
- Format: see Section 1 of `timetable_final_itc2007.ipynb`.

## `generated/` — labelled dataset (built by the notebook)

Created by Section 4 of the notebook. Delete these files to regenerate them.

- `itc2007_timetables.csv`: one row per timetable (6,300 rows, 300 per instance). Columns:
  - `instance`: source instance (`comp01` to `comp21`)
  - `course`, `teacher`, `room`, `curriculum`, `unavailable`, `total`: hard-conflict counts from the exact checker
  - 14 feature columns used by the models
- `itc2007_timetables.npz`: the raw timetables. Array `tt_i` matches CSV row `i`; it has shape `(n_lectures, 2)` with columns `[period, room]`.
