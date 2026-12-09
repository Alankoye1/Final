# Timetable Conflict Checker (Final Exam): Project Explanation

This document explains the whole Final project. It has two parts:

- **Part A: The program.** What the project does, why, how it grew from the Midterm, and what the results mean.
- **Part B: The code.** How each file works, module by module.

A glossary and a list of limitations close the document.

---

# Part A: Explaining the program

## A1. The big idea

A university timetable must follow strict rules. A teacher cannot teach two lectures at the same time. A room cannot host two lectures at the same time. Some lectures are not allowed on some days. Breaking any of these rules is called a **hard violation**.

The Midterm project showed two things on a small, invented problem:

1. A machine learning model can *estimate* whether a timetable is risky.
2. Only an exact rule checker can *prove* a timetable is valid, and only a solver can build a valid one.

The Final project keeps that conclusion and makes everything bigger and more real:

| | Midterm | Final |
|---|---|---|
| Data | 1 invented problem (20 courses) | 67 real benchmark instances, 26,179 events |
| Dataset families | none | ITC-2007, Udine, Toronto, ITC-2019 |
| Labelled timetables | 6,000 | 10,560 |
| Model | Logistic Regression, Random Forest | Graph neural network (GNN), plus three classical baselines |
| What the model says | "this timetable is risky" | "this timetable is risky **and these events are why**" |
| Input | Python objects | benchmark files, PDF files and screenshots |
| Interface | notebook | notebook and a Streamlit web app |

The main result: on 17 instances that the model never saw, the GNN reaches **ROC AUC 0.996** and **F1 0.990**. The best classical model reaches only AUC 0.711. The GNN also points at the right event: for 98.4% of broken timetables, its most suspicious event really is part of a violation.

The main conclusion stays the same as in the Midterm: **the model is a fast guide, not a judge.** The exact checker still gives the final verdict, and the solver still does the repair.

## A2. How the project grew, step by step

The Final project was built in four stages.

1. **Real data (part 1).** The ITC-2007 competition instances (comp01 to comp21) replaced the invented problem. The notebook `timetable_final_itc2007.ipynb` repeats the Midterm method on this real data with Logistic Regression, Random Forest and HistGradientBoosting.
2. **Reading real timetables.** Universities share timetables as PDF files or screenshots, not as benchmark files. The module `timetable_import.py` reads a PDF (text extraction) or an image (OCR), finds the weekly grid, and turns every cell into a lecture record. The checker then runs on those records.
3. **Bigger data and a bigger model.** Three more benchmark families were added (Udine, Toronto, ITC-2019). All four were converted to one common format. A graph neural network was written in pure PyTorch and trained on all of them. The main notebook is `final_multidataset_gnn.ipynb`.
4. **A web app.** `app.py` is a Streamlit app. It checks a benchmark timetable, an uploaded problem file, or a PDF/screenshot. It shows the verdict, a week board, the model scores, and it can repair the timetable.

## A3. The four datasets

All datasets are public research benchmarks. They are stored under `data/`.

| Dataset | Kind of problem | Instances | Files |
|---|---|---|---|
| **ITC-2007** (Track 3) | Curriculum-based course timetabling, Univ. of Udine | 21 (comp01 to comp21) | `.ctt` |
| **Udine** | Same problem type, extra instances (DDS, test, toy, Udine1 to Udine9) | 21 | `.ectt` |
| **Toronto** | Exam timetabling (graph colouring) | 13 | `.crs` + `.stu` |
| **ITC-2019** | Real university class timetabling with weeks, days and 5-minute slots | 12 (+10 published solutions) | `.xml` |

The datasets are very different:

- **ITC-2007 and Udine** have lectures, rooms, curricula (groups of courses that students take together), teachers and forbidden periods. A week has 5 or 6 days of 4 to 9 periods.
- **Toronto** has only exams and students. Two exams that share a student must not be at the same time. There are no rooms. The number of slots is the standard number from the literature for each instance (for example 32 for `car-s-91`). This project places 3 slots on each day and 5 days in each week.
- **ITC-2019** is the most realistic. A class can meet on several days, in some weeks only, for a length counted in 5-minute slots. Rooms can be closed at some times. Rules between classes come from "distribution" constraints and from student enrolments.

## A4. One common format for everything

To train one model on four datasets, every instance is converted to the same structure (the `Instance` class).

- **Events.** One event is one lecture, one class meeting or one exam.
- **Time patterns.** Each pattern is a tuple `(weeks, days, start, length)`. `weeks` and `days` are bitmasks. For example, `days = 0b00101` means Monday and Wednesday. For ITC-2007 a pattern is simply "one day, one period". For ITC-2019 a pattern can be "Mon+Wed, weeks 1 to 13, 10:00, 80 minutes".
- **Allowed times per event.** The list of patterns the event may use.
- **Allowed rooms per event.** The list of rooms the event may use (empty when the event needs no room, as in Toronto).
- **Conflict edges.** Pairs of events that must never overlap in time. They come from a shared teacher, a shared curriculum, shared students, or an explicit rule.

Two time patterns **overlap** when they share at least one week, share at least one day, and their intervals intersect. This rule is computed once for all pairs of patterns and stored as a boolean matrix (`overlap`). After that, every time check is a fast table lookup.

## A5. The exact checker

The checker counts four kinds of hard violation:

| Rule key | Name in the app | Meaning |
|---|---|---|
| `conflict` | Clashing events | Two events joined by a conflict edge overlap in time. |
| `room` | Double-booked rooms | Two events use the same room and overlap in time. |
| `unavailable` | Forbidden times | An event uses a time pattern that is not in its allowed list. |
| `room_unavailable` | Closed or unsuitable rooms | An event uses a room that is not allowed, or the room is closed at that time. |

A timetable is **valid** only if the total is 0. The checker also returns, for each event, whether that event is part of at least one violation. These per-event flags are the labels for the GNN's event-level output.

**How we know the checker is right.** ITC-2019 publishes official solutions that are known to be valid. The checker gives 0 violations on all 10 published solutions. An earlier version of the loader gave false violations, because it also counted class references inside the `<distributions>` section as classes. This was found by this test and fixed.

## A6. The solver

The solver builds a valid timetable, or repairs a broken one.

- **For instances with rooms** (ITC-2007, Udine, ITC-2019) it uses **greedy construction + min-conflicts local search with a tabu list**. The greedy step places the hardest events first (the ones with most conflicts). Then, while violations remain, it picks an event in a violation and moves it to the time and room that cause the fewest violations. A tabu list stops the search from moving the same event back and forth.
- **For Toronto** (no rooms, pure graph colouring) min-conflicts was not strong enough. The solver uses **TabuCol** (Hertz and de Werra, 1987), a classic graph-colouring algorithm, with restarts and several tabu settings.

Results: the solver finds a timetable with 0 hard violations for all 21 ITC-2007 instances, all 13 Toronto instances and 20 of 21 Udine instances. Every ITC-2019 instance also has a valid starting timetable: a published solution where one exists (10 instances), or a solver result. DDS1 is not solved, so it is not used for training.

**Repair** uses the same solver, but it starts from the given timetable instead of an empty one. Because it only moves events that are in a violation, a repair usually moves very few events. In the app test, a timetable with 1,144 events was repaired by moving 3 events.

## A7. Building the labelled dataset

A model needs many timetables, some valid and some broken, with correct labels. They are produced like this for every instance:

1. **Valid bases.** The solver builds up to 4 valid timetables with different random seeds. For ITC-2019, a published solution is also used when one exists.
2. **Safe moves.** Start from a random base and make 40 random moves that do not create any violation. This makes every sample a different valid timetable.
3. **Mistakes.** Choose a number `k` of mistakes with the same distribution as the Midterm: P(k=0..6) = 0.40, 0.25, 0.15, 0.08, 0.06, 0.04, 0.02. Each mistake moves one event in one of four ways: onto the time of a conflicting event, into a busy room at the same time, onto a forbidden time, or to a random allowed time and room.
4. **Labels from the checker.** The exact checker labels the result. The labels are not taken from `k`, because a "mistake" can by chance create no violation. Each sample stores the graph label (valid or not), the per-event labels and the counts of each rule.

Each instance gives 160 timetables. With 66 usable instances, this is **10,560 timetables**. About 42% are valid. The data is cached in `data/generated/graphs/<instance>.npz`.

## A8. Why a graph neural network

The Midterm turned a timetable into about 10 summary numbers (for example "the busiest slot has 4 events") and trained a classifier on them. This works on one small problem but fails here, for two reasons:

- **Sizes differ hugely.** An instance can have 30 events or 8,000 events. Summary numbers mean different things at different sizes.
- **A violation is local.** It is about two specific events and their exact times. Summary numbers hide which events are involved.

A timetable is naturally a **graph**: events are nodes, and "must not overlap" pairs and "same room" pairs are edges. A GNN reads that graph directly. It works for any size, and it can give a score to every event and every edge, not just to the whole timetable.

## A9. How the GNN sees a timetable

**Nodes (48 features per event):**

- 30 features of the event's current time: 20 week bits, 7 day bits, start, end and length (as a fraction of the day).
- 11 features that do not depend on the timetable: event size, number of conflicts, share of times that are allowed, whether the event needs a room, and the 7 days on which the event is allowed.
- 3 room features: whether a room is used, the room's size, and students divided by capacity.
- 4 features that say which dataset the instance comes from.

**Edges (8 features per edge):**

- Whether the edge is a conflict edge or a same-room edge, and the weight of the conflict (for example, number of shared students).
- The relative time position of the two events: do they share a day, do they share a week, the gap between the two intervals (negative when they intersect), and the length of each event.

Edges are added in both directions. Same-room edges are rebuilt for every timetable, because they depend on the room assignment.

**Three outputs ("heads"):**

1. **Edge head:** does this pair of events really clash?
2. **Node head:** is this event in a violation? An event's score is the maximum of its own score and the scores of its edges.
3. **Graph head:** is the whole timetable broken? It reads the average and the maximum of all event states, and the highest event score.

## A10. Training, and what went wrong first

The first version of the GNN **did not learn**. Its ROC AUC stayed between 0.51 and 0.54, which is close to guessing. The cause: the model received the absolute time of each event, but nothing that compared the times of two connected events. To find a clash, it had to learn the full "overlap" rule from scratch, from a weak graph-level signal.

Three changes fixed it:

1. **Edge geometry.** Every edge now carries "share a day", "share a week" and "gap between intervals". These are the *parts* of the overlap rule, not the answer itself.
2. **An edge head.** The model predicts a clash for each pair, and an event's score is the maximum over its pairs.
3. **Edge-level supervision.** During training, each edge also has a label from the checker (do the two events really overlap). This gives the model many small, clear training signals instead of one signal per timetable.

After these changes, the model reached validation AUC 0.989 after the first epoch.

**Training setup:**

- **Split.** 17 instances are held out for the final test: ITC-2007 comp16 to comp21; Udine DDS5, DDS6, test4, Udine8, Udine9; Toronto pur-s-93, ute-s-92, yor-f-83; ITC-2019 pu-cs-fal07, tg-spr18, yach-fal17. The test set contains whole instances that were never seen, not just new timetables of seen instances. From the training instances, 15% of the timetables are kept for validation.
- **Loss.** Binary cross-entropy for the graph, node and edge outputs, added together. Event labels get a positive weight of 10, because most events are not in a violation.
- **Optimiser.** AdamW with a cosine learning-rate schedule.
- **Speed.** bf16 mixed precision on an RTX 3060 (6 GB). Batches are packed by size (nodes and edges), so a batch of large ITC-2019 graphs and a batch of small ITC-2007 graphs use about the same memory.
- **Model selection.** Three settings were tried for 5 epochs on half of the training data. The best was hidden size 64, 3 layers, learning rate 0.001. It was then trained for 15 epochs. The full training took 48.8 minutes.

## A11. Results

**Timetable level, on the 17 held-out instances:**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.581 | 0.584 | 0.986 | 0.733 | 0.567 |
| Random Forest | 0.634 | 0.659 | 0.773 | 0.711 | 0.711 |
| HistGradientBoosting | 0.631 | 0.660 | 0.761 | 0.707 | 0.701 |
| **GNN** | **0.989** | **1.000** | **0.980** | **0.990** | **0.996** |

The three classical models use the Midterm approach: about 20 summary features per timetable. Logistic Regression has high recall only because it says "broken" for almost everything. Its AUC of 0.567 shows it barely separates the classes.

**GNN ROC AUC per dataset:** ITC-2007 0.995, ITC-2019 0.985, Toronto 1.000, Udine 0.997. The model works on all four families with one set of weights.

**Event level:**

- Event ROC AUC: 0.998.
- Precision at threshold 0.5: 1.000. Recall at 0.5: 0.986.
- For 98.4% of broken timetables, the single most suspicious event really is in a violation.

## A12. What the GNN misses, and why the checker stays

The GNN has a precision of 1.000: when it says "broken", it is always right. But it misses some broken timetables. All 31 missed timetables (2.7% of the ones it rated safe) have the same cause: a **forbidden time**. The model sees on which *days* an event is allowed, but not on which *periods*. So when an event moves to a forbidden period on an allowed day, the model cannot see it. Timetables with exactly one violation are the hardest: recall there is 0.854.

This is a clear and honest limit. It also explains the design of the app:

> The exact checker gives the verdict. The GNN tells you where to look first. The solver repairs.

A model is still useful because it gives a ranked list of suspicious events and works the same way on any instance size. But it should never be the only judge of whether a timetable is valid.

## A13. Reading real timetables (Excel, PDF and images)

Real timetables arrive as documents. The importer understands two layouts.

### Layout 1: one grid per group

- Day names across the top (Mon, Tuesday, and so on), or down the left side.
- Period labels on the other side (P1, Period 2, 08:30, and so on).
- In each cell: course code, teacher and room, for example `CS101 Dr. Ahmed R101`.
- The group name in a title, for example `Group: CS-Y1`.

The steps are:

1. **Read words with positions.** For a text PDF, `pdfplumber` gives every word and its box. For an image (or a scanned PDF), EasyOCR does the same.
2. **Find the grid.** Day headers give the columns and period labels give the rows. When the day names are stacked vertically, the grid is rotated, so x and y are swapped before reading. Every other word goes to the cell whose row and column it falls in.
3. **Parse each cell.** A course code, a teacher name (after "Dr.", "Prof." and similar) and a room are found with simple patterns. OCR mistakes such as letter O for digit 0 and letter l for digit 1 are corrected inside codes.

The `samples/` folder has a PDF and two screenshots with two planted errors: Dr. Ahmed teaches CS101 and CS201 at the same time on Monday P1, and room R101 holds MATH101 and NET201 on Tuesday P2. The checker finds both.

### Layout 2: a department table with one row per group

This is the layout of the Erbil Polytechnic University weekly table, and of many tables made in Excel:

- The **columns** are hours (`8.30-9.30`, `9.30-10.30`, ...).
- Every **row** is one student group (`Sem3 GA`, `sem5 GB`, ...). A Stage column (`Second(s3)`) gives the semester.
- The **days** are blocks of rows, with the day name written as rotated text in a coloured column.
- A **cell** can span several hours (merged cells) and holds one line such as `Data Structure Lab 2 (Mr.Kosrat + Mr.Milad + Mr.Rasti)` or `DBMS (Mrs.Areen) Hall 1`.

**From Excel (`.xlsx`)** the table is read exactly with `openpyxl`. Merged cells tell exactly which hours a lecture covers, and the day names are plain text. This is the most reliable input.

**From an image or a PDF**, OCR alone cannot know which hours a merged cell covers, so the table structure is read from the picture itself:

1. A first OCR pass over the page finds the row of times, the `Group`, `DAY` and `Stage` headers, and the vertical lines of the header give the hour columns.
2. The horizontal lines in the group column separate the group rows.
3. The coloured day column separates the day blocks. The rotated day names are read by turning that crop in several directions. If they cannot be read, the blocks are named in order from the "first day of the week" setting (Sunday by default).
4. In each row, a cell border can only lie on an hour boundary. A boundary counts as a border when a dark vertical line is there and no word crosses it. Tall letters in thin rows would otherwise look like lines.
5. Every cell is then read on its own: the grey watermark and the fill colours are removed with a contrast stretch, the crop is enlarged, and OCR reads one line. This is much more accurate than the page-wide OCR.
6. The cell text is split into course, teachers and room, even when OCR drops the brackets: the first title (Mr, Mrs, Miss, Dr, also as OCR misreads them) starts the teacher list.
7. Teacher names are matched by similarity, so OCR variants of one name ("Kosrat", "Kosral") count as the same person. A room without a number ("Hall") is treated as unknown, so it cannot create a false double booking. If two rows of one day get the same group label (an OCR misreading), they are kept apart instead of being reported as a group clash.

On the EPU screenshot, this reads 173 lecture-hours over the 5 days in about 36 seconds with the GPU (about 5 minutes on a CPU). It finds a real clash: on Sunday, Mr. Kosrat is listed for "Data Structure Lab 2" with sem5 GA and "Data Structure" with sem5 GB at the same hours. OCR still misreads some small text, so the app shows the list of what was read, and an Excel file should be used when possible. `samples/sample_department_table.xlsx` is a small table in this layout with one planted teacher clash and one planted room clash.

### Building the instance

Every lecture hour becomes one event. Two events get a conflict edge when they share a teacher (a lecture can have several teachers) or a group. Two events in the same room at the same time are a double booking. The real day names and hour labels are kept, so the app shows "Sun 8.30-9.30" instead of "Mon P1". The checker and the GNN then run as usual.

## A14. The web app

Start the app from the `Final` folder:

```
python -m streamlit run app.py
```

`python app.py` also works: the file restarts itself through Streamlit.

The page has two areas: the **sidebar** on the left, where you choose what to check, and the **main page**, which shows the analysis.

### The sidebar

From top to bottom:

1. **Header.** A small grid logo (one red cell stands for a clash), the name "Timetable checker" and one line that says what the app does.
2. **What do you want to check?** Three options, shown as clickable cards with a short caption:
   - **A benchmark timetable** (67 real instances from 4 datasets).
   - **My problem file** (`.ctt`, `.ectt`, ITC-2019 `.xml`, or Toronto `.crs` with its `.stu`). The solver builds a valid timetable and adds the chosen number of mistakes.
   - **My timetable (Excel, PDF or image)**: a department table or single-group timetables (see A13). Excel is read exactly, images with OCR. A "first day of the week" setting names the day blocks when the rotated day names cannot be read. Reading is cached, so OCR runs only once per file. After reading, an expander lists the lectures that were found, so you can check what OCR read before trusting a clash.
3. **Instance** (benchmark only). Pick a dataset and an instance.
4. **Timetable** (benchmark only). A two-button switch:
   - **Stored sample:** one of the 160 labelled timetables of this instance, chosen by its number.
   - **Add mistakes:** a valid timetable from the solver, plus a number of mistakes you choose with a slider. A random seed makes the result repeatable.
5. **Upload** (file options only). The file picker.
6. **Result.** A box with a coloured bar: green and "Valid", or red and "N violations". It also shows how many events are in a violation, the GNN risk and how many mistakes were injected. This box stays visible while you change the inputs, so you can compare at a glance.
7. **Footer.** A reminder that the verdict comes from the exact checker, and that the GNN was tested on 17 unseen instances (ROC AUC 0.996).

### The main page

At the top, the page shows the instance name in large type, the kind of problem under it, and four size figures on the right: events, rooms, time patterns and pairs that must not overlap. Below that there are three tabs.

The **Check timetable** tab shows:

1. **The verdict.** "Valid timetable" or "N hard violations found", with a count for each of the four rules. This comes from the exact checker.
2. **The week board.** The largest element on the page, across the full width. A grid of days by periods (or hours for ITC-2019, or week and day for Toronto). Darker blue means more events in that cell. Red means the cell holds an event that breaks a rule. Hover over a cell to see its events.
3. **Model opinion.** One strip with the GNN risk and the summary-feature model risk as bars, and a note that a score is not a proof.
4. **Where the problems are.** The exact list of violations, next to the 12 events the GNN finds most suspicious. A check mark shows whether each event really is in a violation.
5. **Repair.** The button runs the solver from the current timetable. The page shows which events moved (before and after) and a new week board.

The **Model performance** tab shows the test table, ROC AUC per dataset for every model (the GNN in red, the classical models in shades of grey-blue), the GNN training curve, and a short note on what the GNN misses. The **Datasets** tab shows all 67 instances on a scatter plot of events against must-not-overlap pairs (log scales, one colour per dataset), with the full table below it.

### Design choices

- **One colour language everywhere.** Blue means "events here" (darker means more). Red means "a rule is broken". Green means "valid". The same colours appear in the verdict, the week board, the sidebar result box and the charts.
- **Plain names.** The app says "Clashing events" and "Forbidden times", not the internal keys `conflict` and `unavailable`.
- **The checker first, the model second.** The verdict at the top comes from the exact checker. The model scores sit to the side, with a note that a score is a probability, not a proof.
- **Two fonts with clear jobs.** Archivo, a slightly narrow typeface like the one on printed timetable boards, is used for headings and big numbers. Public Sans is used for all other text.
- **Quiet style.** White panels with thin borders, no gradients and no all-caps labels. The week board is the one large visual element. The Streamlit toolbar is hidden (`toolbarMode = "minimal"` in `.streamlit/config.toml`).

## A15. How to run everything

The project uses two Python environments on this computer:

- **Anaconda base** (`~/anaconda3/python.exe`): for the app and the notebooks. It has Streamlit, pdfplumber, EasyOCR and CPU PyTorch.
- **Python 3.14 with CUDA PyTorch**: for training the GNN on the GPU.

Commands, all run from the `Final` folder:

| Task | Command |
|---|---|
| Install packages | `python -m pip install -r requirements.txt` |
| Build the labelled dataset | `python scripts/build_dataset.py` |
| Train the GNN and baselines | `python scripts/train_all.py` |
| Rebuild the main notebook | `python scripts/build_gnn_notebook.py` |
| Run the app | `python -m streamlit run app.py` |

The trained models are already in `models/`, and the results are in `reports/`. The notebook has two switches, `RETRAIN` and `RUN_ALL_SOLVERS`. Both are `False` by default, so the notebook loads saved results and runs in a few minutes.

---

# Part B: Explaining the code

## B1. Folder structure

```
Final/
├── app.py                          Streamlit web app
├── timetable_import.py             PDF / screenshot reader
├── timetable_final_itc2007.ipynb   Part 1 notebook (ITC-2007, classical models)
├── final_multidataset_gnn.ipynb    Main notebook (four datasets, GNN)
├── requirements.txt
├── .streamlit/config.toml          App theme
├── timetabling/                    The library used by everything
│   ├── core.py                     Instance, overlap, checker
│   ├── loaders.py                  Readers for the four file formats
│   ├── solver.py                   Min-conflicts + TabuCol
│   ├── generate.py                 Labelled dataset generator
│   ├── features.py                 Summary features for the baselines
│   ├── gnn.py                      Graph construction and the GNN
│   ├── train.py                    Training, metrics, baselines
│   └── imported.py                 Imported records -> Instance
├── scripts/                        build_dataset.py, train_all.py, build_gnn_notebook.py
├── data/                           itc2007, udine, toronto, itc2019, generated
├── models/                         gnn.pt, baseline_*.joblib
├── reports/                        CSV and JSON results
└── samples/                        Sample PDF and screenshots with planted clashes
```

## B2. `timetabling/core.py`: the common format and the checker

**`Instance` (dataclass).** Holds one problem in the common format:

- `name`, `dataset`, `n_days`, `n_weeks`, `slots_per_day`.
- Time patterns as parallel arrays: `t_weeks`, `t_days`, `t_start`, `t_length`.
- `event_names`, `event_size`, `event_times` (allowed pattern indices per event), `event_rooms` (allowed room indices per event).
- `room_names`, `room_capacity`, and room unavailability.
- `edges` (an array of event pairs) and `edge_weight`.

After creation it computes derived data once: the `overlap` matrix, a fast lookup of allowed times, `needs_room` and `degree` (number of conflict edges per event).

**`time_overlap(inst)`.** Builds the overlap matrix with NumPy broadcasting. Two patterns overlap when `weeks_a & weeks_b != 0`, `days_a & days_b != 0`, and `start_a < start_b + length_b` and `start_b < start_a + length_a`.

**`check(inst, time, room, per_event=False)`.** `time[e]` is the pattern index of event `e`, and `room[e]` its room index (or -1). The function:

- For `conflict`: looks up `overlap[time[a], time[b]]` for every edge `(a, b)` at once.
- For `room`: groups events by room and checks overlap inside each group.
- For `unavailable`: checks whether `time[e]` is in the allowed list.
- For `room_unavailable`: checks the allowed rooms and the room's closed times.

It returns a dict of counts plus `total`. With `per_event=True` it also returns a boolean array that marks every event in at least one violation.

**`list_violations(...)`** gives readable lines such as `conflict (same teacher): CS101 Mon P1 and CS201 Mon P1`. **`describe_time`** formats a pattern as text.

## B3. `timetabling/loaders.py`: reading the four formats

- **`load_cbctt(path, dataset)`** reads `.ctt` and `.ectt` files. It creates one event for each lecture of each course. Time patterns are "one day, one period". Conflict edges join lectures of the same course, of the same teacher, and of courses in the same curriculum. `UNAVAILABILITY_CONSTRAINTS` remove allowed times. In `.ectt` files, `ROOM_CONSTRAINTS` remove allowed rooms.
- **`load_toronto(crs_path)`** reads the course file (exam and number of students) and the `.stu` file next to it (one line per student, with the exams the student takes). Every pair of exams with a shared student gets a conflict edge, weighted by the number of shared students. The slot count comes from the `TORONTO_SLOTS` table.
- **`load_itc2019(path)`** reads the XML. It walks only the classes inside `<courses>`. Each `<time>` option of a class becomes a pattern (`weeks`, `days`, `start`, `length` from the bit strings). Room options and room unavailability are kept. Hard `SameAttendees` and `NotOverlap` distributions become conflict edges. Students enrolled in courses add more edges.
- **`load_itc2019_solution`** reads a published solution and maps it to `(time, room)` arrays.
- **`load_all(data_dir)`** loads every instance and solution and returns `(instances, solutions)`.

## B4. `timetabling/solver.py`: building and repairing

**`State`** keeps the current timetable and an occupancy table for fast cost updates.

- `option_costs(e)` returns a matrix of costs: one row per allowed time and one column per allowed room. The cost of a time for conflicts is computed with one matrix product: `overlap[options] @ occupancy.T`.
- `assign(e, t, r)` moves an event and updates the tables.

**`tabucol(inst, time, seed, max_iters, alpha, base)`** is the graph-colouring search for Toronto. At each step it takes the best move of an event that is in a conflict, even when that move makes things worse, unless the move is tabu. A move stays tabu for `alpha * conflicts + random(base)` steps.

**`solve(inst, seed=0, max_steps=30000, start=None)`**:

- Instances without rooms: runs TabuCol restarts with the settings `[(0.6, 50), (1, 30), (0.6, 10), (2, 10)]`, repeated three times, at 40,000 iterations each. It stops at the first valid result.
- Other instances: greedy construction (hardest events first) if `start` is `None`, then min-conflicts with a per-event tabu list.

It returns `(time, room, steps)`.

## B5. `timetabling/generate.py`: the labelled dataset

- `K_PROBS` is the distribution of the number of mistakes. `MISTAKES = ["conflict", "room", "unavailable", "random"]`.
- **`valid_bases(inst, known, n_bases=4, seed)`** collects valid timetables from the solver (plus a published solution when given). It returns them and how many are valid.
- **`safe_moves(inst, time, room, n_moves, rng)`** picks random events and moves each to a random option of cost 0.
- **`inject_mistake(inst, time, room, rng)`** makes one mistake of a random kind:
  - `conflict`: move the event to a time that overlaps a neighbour's time.
  - `room`: put the event in another event's room at an overlapping time.
  - `unavailable`: move the event to a time that is not allowed.
  - `random`: any allowed time and room.
- **`generate_instance`** produces 160 samples (base, then 40 safe moves, then `k` mistakes, then the checker labels).
- **`generate_all`** runs all instances in parallel with joblib and writes the `.npz` cache.

## B6. `timetabling/features.py`: summary features for the baselines

- **`instance_features(inst)`**: size and density numbers, such as log of events, rooms per event, conflict density, mean degree, share of allowed times, and the dataset.
- **`timetable_features(inst, time, room)`**: crowding numbers, such as the most events in one time, the spread of events over times, the most conflict neighbours on the same day, room use, and capacity ratios.

Together they make about 20 numbers per timetable. This is the Midterm method, scaled to the new data.

## B7. `timetabling/gnn.py`: the graph neural network

**Pre-computed tables:**

- `time_table(inst)`: a `(patterns, 30)` table: 20 week bits, 7 day bits, start, end and length.
- `static_table(inst)`: the 11 fixed event features and the dataset one-hot.
- `InstanceGraph(inst)`: stores these tables and the conflict edges in both directions. `node_features(time, room)` assembles the 48 features for one timetable. `room_edges(room)` builds the same-room edges by sorting events by room.

**`make_batch(items, device)`** joins several timetables into one big graph. Node indices are shifted so the graphs do not touch. It fills the 8 edge features, the edge labels (`overlap[time_src, time_dst]`), the node labels and the graph labels.

**`MessageLayer`** is one round of message passing:

1. For every edge, a small network reads both endpoint states, both raw time vectors and the edge features, and produces a message.
2. Messages arriving at each node are combined in two ways: sum (`index_add_`) and maximum (`scatter_reduce` with `amax`). The maximum helps because one clash is enough to make an event bad.
3. An update network combines the old state with both aggregates. A residual connection and LayerNorm keep training stable.

**`TimetableGNN(hidden, layers, dropout)`**: input network, then `layers` message layers, then the edge, node and graph heads described in A9. The edge logits are kept in `self.last_edge_logit` for the loss and for explanations.

**`loss_fn`** adds the graph loss, the weighted node loss and the edge loss.

**`sample_cost`, `node_budget_batches`** pack samples into batches whose total cost (`nodes * 8 + edges`) stays under a budget. This avoids GPU out-of-memory errors on the largest ITC-2019 graphs.

**`predict(model, samples, device, budget)`** returns graph probabilities and per-event probabilities. It uses bf16 autocast on CUDA.

**`save_model` / `load_model`** store the weights with the model configuration.

## B8. `timetabling/train.py` and `scripts/train_all.py`

- `TEST_INSTANCES` lists the 17 held-out instances.
- `build_samples` loads the cached `.npz` files and skips instances without a valid base (DDS1).
- `add_validation` moves 15% of the training samples into a validation set.
- `train_gnn(...)` is the training loop: AdamW, cosine schedule, mixed precision, graph + node + edge loss. It keeps the epoch with the best validation AUC.
- `binary_metrics` computes accuracy, precision, recall, F1 and ROC AUC.
- `baseline_table` trains and tests Logistic Regression, Random Forest and HistGradientBoosting on the summary features.

`scripts/train_all.py` runs the small search, the final training and the baselines. It writes `models/` and these reports: `test_results.csv`, `test_predictions.csv`, `gnn_history.csv`, `gnn_search.csv`, `gnn_node_metrics.json`, `dataset_index.csv`, `baseline_features.csv` and `train_log.txt`.

## B9. `timetable_import.py`, `timetable_rows.py` and `timetabling/imported.py`

`timetable_import.py` (layout 1 and the file handling):

- `read_pages(path)` returns, for every page, the words with their boxes and the page image. Text PDFs use pdfplumber. Images and scanned pages use EasyOCR, after enlarging the image to at least 2,800 pixels wide. EasyOCR uses the GPU when PyTorch finds one.
- `parse_grid(words)` reads layout 1. It also handles the rotated grid and OCR boxes that hold several words.
- `fix_code` corrects OCR letter/digit confusions in codes.
- `_read_cell(crop)` reads one cell of layout 2 (contrast stretch, enlarge, OCR). `_read_rotated(crop)` reads the rotated day names.
- `read_timetable(paths, first_day)` reads every file and page with the right parser and returns one table of records. Pages without a timetable are skipped and listed. If nothing can be read, it raises `TimetableReadError` with the reasons and the text that was found.

`timetable_rows.py` (layout 2):

- `looks_like_group_rows(words)` checks for a row of at least 3 time ranges.
- `parse_group_rows(img, words, ...)` finds the hour columns, group rows, day blocks, stage labels and cells from the image, as described in A13.
- `parse_group_rows_xlsx(path)` reads the same layout from Excel, using the merged cells.
- `split_cell`, `teacher_key`, `room_key` and `cluster` split the cell text and match spellings.

`timetabling/imported.py`:

- `records_to_generic(df)` turns the records into an `Instance` plus the `(time, room)` arrays. It makes one event per lecture hour and adds conflict edges for shared teachers and shared groups. A lecture without a known room gets no room. It stores the day names and hour labels in `inst.meta`, which `describe_time` and the week board use.

The first lines of `timetable_import.py` and `app.py` set `KMP_DUPLICATE_LIB_OK=TRUE`. In Anaconda, PyTorch and EasyOCR each load an OpenMP library, which otherwise stops the program with `OMP: Error #15`.

## B10. `app.py`: the Streamlit app

1. **Start-up checks.** If a required package is missing, the app prints which Python it runs on and how to install the packages, then stops. When started as `python app.py`, it restarts itself with `streamlit run`.
2. **Style.** One CSS block, injected with `st.markdown(..., unsafe_allow_html=True)`, loads the Archivo and Public Sans fonts and styles the verdict strip, the risk bars, the tabs and the sidebar. The colours are in `.streamlit/config.toml` (the Streamlit theme) and in constants at the top of the file: ink `#1B2A41`, slot blue `#2F5D8A`, clash red `#B42318`, valid green `#1E7F5C`.
3. **Cached resources.** `benchmark()` loads the 67 instances once. `models()` loads the GNN and the HistGradientBoosting model once. Both use `@st.cache_resource`, so they are not reloaded when the page reruns.
4. **Sidebar.** Builds `inst`, `time` and `room` from the chosen source.
   - `side_head(text)` draws a section heading with a thin line above it.
   - The source picker is an `st.radio` with `key="source"`. Streamlit gives it the CSS class `st-key-source`, and the CSS uses that class (with `:has(input:checked)`) to draw each option as a card and highlight the selected one.
   - The timetable mode is an `st.segmented_control` (the two-button switch).
   - `truth_k` remembers how many mistakes were injected, for the result box.
   - The **Result** box is drawn after the analysis (step 5), because it needs the checker result and the GNN risk. Streamlit still places it in the sidebar, under the inputs.
5. **Analysis.** Runs `check`, the GNN (`predict`) and the baseline.
6. **Drawing.** `verdict_html` builds the verdict strip. `board_data` and `week_board` build the Altair heatmap, with special handling for ITC-2019 hours and Toronto weeks. `violation_table` turns the checker's list into a table.
7. **Repair.** The result is kept in `st.session_state`, so it survives the page reruns that Streamlit makes on every click.

## B11. The notebooks

- **`timetable_final_itc2007.ipynb`** (part 1): ITC-2007 only, classical models, test on comp16 to comp21, and the PDF/screenshot demo.
- **`final_multidataset_gnn.ipynb`** (main): datasets, checker validation on published solutions, solver results, dataset generation, the GNN (including the failed first attempt and its fix), results, the model as a safety filter, a worked example and the conclusion. It is generated by `scripts/build_gnn_notebook.py`, so the notebook and the code stay in sync.

---

# Glossary

- **Hard violation:** a broken rule that makes a timetable unusable.
- **Event:** one lecture, class meeting or exam.
- **Time pattern:** a set of weeks, days, a start slot and a length.
- **Conflict edge:** a pair of events that must not overlap.
- **Overlap:** two patterns share a week and a day, and their intervals intersect.
- **Instance:** one timetabling problem (for example comp01).
- **Held-out instance:** an instance never used in training or model selection.
- **GNN (graph neural network):** a neural network that works on a graph by passing messages along its edges.
- **Message passing:** each node collects information from its neighbours and updates its own state.
- **Head:** the final small network that produces one kind of output (edge, node or graph).
- **ROC AUC:** the probability that the model gives a broken timetable a higher score than a valid one. 0.5 is guessing, 1.0 is perfect.
- **Precision:** of the timetables the model calls broken, the share that really are broken.
- **Recall:** of the broken timetables, the share that the model finds.
- **Min-conflicts:** a local search that repeatedly moves a violating event to its least bad option.
- **Tabu list:** a short memory of recent moves that the search may not undo for a few steps.
- **TabuCol:** a tabu-search algorithm for graph colouring.
- **OCR:** optical character recognition, reading text from an image.

# Limitations

- The GNN cannot see forbidden *periods*, only forbidden *days*. It misses most single "forbidden time" mistakes. The checker covers this.
- Only hard rules are modelled. Soft rules (for example, student gaps or room stability) are not scored.
- Udine DDS1 is not solved by the solver, so it is not in the dataset.
- The mistakes are synthetic. Real human mistakes may look different.
- The PDF/image reader understands two layouts (A13). OCR of small text makes mistakes in names, so clashes found in an image should be checked against the list of what was read. Excel input has no such errors. Day names in other languages (Kurdish, Arabic) are not read.
- ITC-2019 instances are large. Training needs a GPU to finish in under an hour; the app runs the model on the CPU.
