# Harvest kWh Prep

These notebooks turn raw 15-minute kWh meter readings from Harvest into checked monthly and annual kWh for each meter and building. Bad readings (broken meters, stuck values, restarts, spikes) are found, reviewed and corrected along the way.

This README tells you **which notebook to run, when, and in what order**. Each notebook also has detailed instructions in its first markdown cells. Read those when you run it for the first time.

---

## Quick reference

| When                                                                                | What to run                                                                                                       |
| ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| **Every month**, about a week after the month ends                            | Notebook 5 (Gilmore swap on the new export) → Notebook 1 (two passes) → Notebook 4                              |
| **Every year**, after June ends                                               | Notebook 5 (Gilmore swap) → Notebook 1 in annual mode (two passes, then Insert) → Notebook 4 in annual mode → Notebook 3 (square footage) |
| **Once in a while** (every few months, or when a meter looks broken or fixed) | Notebook 0 ([step-by-step](#4-broken-meter-maintenance-notebook-0)). The next Notebook 1 run picks up the changes. |

| Notebook                       | Purpose                                                                                                                                                                    |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0.meter_maintenance.ipynb`  | Maintain the list of broken meters (`running_list_broken_meters.csv`).                                                                                                   |
| `1.kwh_end_points.ipynb`     | **Main notebook.** Finds and corrects bad readings, then calculates the official monthly and annual kWh.                                                             |
| `3.sf_report.ipynb`          | **Annual only.** Copies each building complex's total square footage into `building_complex_master_sheet_fyXX.csv`. See [Notebook 3](#notebook-3-square-footage). |
| `4.kwh_processing_all.ipynb` | Applies the same corrections, interpolates gaps, and creates the 15-minute interval kWh files for uploading and energy_disagg.                                             |
| `5.extra.ipynb`              | Data file helpers: the **Gilmore Hall swap (every new export)**, plus combining exports and checking a file's dates. See [Notebook 5](#notebook-5-data-file-helpers). |

---

## 1. Where everything is

- **Code:** this repo. `notebooks/` has the notebooks. `modules/data_clean.py` has the shared functions; the notebooks import it as `dc`.
- **Data:** the `data/` folder. It is **not in git** (see `.gitignore`), so the only copy is on the server.
- **Server:** the campus energy server, folder `/home/campusenergy/shared/harvest_aurora/`. It has the same layout as this repo, with `data/` included. Log in with your own account.

```
data/
  inputs/      raw Harvest exports, e.g. harvest_kwh_15min_260701-261204.csv
  extracts/    files you maintain or review:
                 meter_info.csv                    meter -> building, end_use (main / submeter)
                 running_list_broken_meters.csv    known broken periods (edit through notebook 0)
                 special_meter_candidates.csv      problems found by notebook 1, for review
                 fyXX_annual_kwh.csv               annual template filled by notebook 1 (Insert)
                 building_complex_sf_fyXX.csv      square footage per building complex (input to notebook 3)
                 building_complex_master_sheet_fyXX.csv   master sheet, square footage filled by notebook 3
  outputs/
    sf_report_fyXX.csv                             complexes notebook 3 couldn't fill in
    special_meters_corrections_master_sheet.csv    every correction ever approved (built by notebook 1)
    annual_monthly/   official monthly / annual kWh (notebook 1)
    plots/            review PDFs (notebook 1)
    4/, plots/4/      interval files and plots (notebook 4)
    maintenance/      notebook 0 log, reviewed copy and PDFs
```

### Opening the notebooks on the server

The Python environment (.venv) lives in the shared folder, not in `harvest_aurora`, so VS Code has to be opened at the shared folder for it to find the venv.

1. In VS Code, connect to the server with **Remote-SSH**, using your own account.
2. **File → Open Folder** and open **`/home/campusenergy/shared`**. Open this folder, not `harvest_aurora`.
3. In the Explorer, go to `harvest_aurora/notebooks/` and open a notebook.
4. **Select Kernel** (top right) → **Python Environments** → choose the venv in `/home/campusenergy/shared` (`.venv`). It already has every package these notebooks need: `numpy`, `pandas`, `matplotlib`, `openpyxl`, `scikit-learn`.
5. Run the cells. The notebooks use paths like `../data/`, which point to `harvest_aurora/data/`.

> **When you're done, fix the file permissions.** The notebooks create new output files, and other people can't edit them until you run this in the VS Code terminal:
>
> ```Shell
> cd /home/campusenergy/shared
> ./fix_permissions.sh
> ```
>
> Run it once at the end of your session. You don't need it if you only edited existing files. See `permission_instruction.txt` in the shared folder.

---

## 2. Monthly workflow

Run this about **one week after the month ends** (or longer), so there is data after the month to fill gaps at its end.

### Step 1: Download the data

Download a Harvest kWh export (15-minute, cumulative readings) that runs from the **start of the fiscal year (July 1) or earlier through today**. Save it in `data/inputs/` with a name like `harvest_kwh_15min_YYMMDD-YYMMDD.csv`.

- The whole file is used. Earlier data helps scaling, and data after the month helps fill gaps at the month end.
- The file must cover the whole month. If it doesn't, notebook 1 stops with an error.
- If one export can't cover the whole period, or you want to check a file's dates, use the helpers in [notebook 5](#notebook-5-data-file-helpers).

**The data file must be a CSV with exactly these three columns** (the column order doesn't matter):

| Column            | What it holds                                                                                  | Example                 |
| ----------------- | ---------------------------------------------------------------------------------------------- | ----------------------- |
| `datetime`      | Timestamp of the reading, every 15 minutes, `YYYY-MM-DD HH:MM:SS`                            | `2026-07-06 00:15:00` |
| `meter_name`    | Meter name, spelled exactly as in `data/extracts/meter_info.csv`                             | `admin_serv_1`        |
| `meter_reading` | **Cumulative** kWh counter reading (the running total, not the usage in each 15 minutes) | `1528687.0`           |

> **Gilmore Hall swap: do this for every new Harvest export, before running any notebook.**
> In Harvest exports, `gilmore_hall_main_a` and `gilmore_hall_main_b` are swapped compared to Aurora (the reference) from 2025-07-23 09:45 on. Fix each new file with the swap cell in `notebooks/5.extra.ipynb`:
>
> 1. In `harvest_files`, list **only the new file(s)**.
> 2. Run the cell **once**. It overwrites the file in place, so running it twice swaps the names back to wrong.
> 3. Check the printout: it shows how many rows were switched for each meter.

### Step 2: Notebook 1, first pass (find problems)

In the **Parameters** cell (Section 1):

```python
Checked = False
Clear_Candidates = True
Run_Mode = "monthly"
report_month = "2026-11"            # the month you are reporting
var_file_name = "harvest_kwh_15min_....csv"
```

Run all cells. The notebook stops at the `Checked = False` cell.

### Step 3: Review

**Start with the review PDF.** It's the main review tool. Go through `data/outputs/plots/review_special_meters_plots_yyyy-mm.pdf` to see every candidate quickly: one page per meter with a problem, and the legend on the first page.

Only when a plot shows something that needs fixing, find that meter's row in `data/extracts/special_meter_candidates.csv` and set `solution` and `approved = 1`. Rows that look fine can be left blank, so you don't need to go through the CSV row by row.

**Broken meters in the review PDF (red spans):** the PDF also shows meters on the broken list, labeled with their status and dates. These aren't candidates and aren't fixed in the CSV. If a broken period looks wrong (the meter is working again, or the dates are off), fix it with [notebook 0](#4-broken-meter-maintenance-notebook-0). If you do that before Step 4, the second pass picks up the change automatically. Otherwise it's used from the next run.

| `solution`  | Use when                                                                                                       |
| ------------- | -------------------------------------------------------------------------------------------------------------- |
| `remove`    | The readings in the window are wrong (spike, dip, fake restart). They are removed and the gap is interpolated. |
| `broken`    | The meter is broken from this point on. It is added to the broken list.                                        |
| `div100`    | The meter reports 100 times too high in the window.                                                            |
| `no_interp` | The readings in the window should stay blank in notebook 4 (not interpolated).                                 |
| *(blank)*   | No action. Real restarts and "no fix" edge gaps are left blank.                                                |

The full rules are in the **Candidate solutions** table at the top of notebook 1.

**Fixed automatically, no review needed:** stuck runs (the same reading 50+ times, set by `stuck_run_threshold`) and recovered drops (dips that recover within 1 hour, e.g. the daylight saving hour). They show up as **gray dots** in the plots. If one is wrong, delete its row from the master sheet.

### Step 4: Notebook 1, second pass (apply and calculate)

```python
Checked = True
Clear_Candidates = False     # important: True would delete your approvals
```

Run all cells. Your approved rows are moved into `special_meters_corrections_master_sheet.csv` and applied. The monthly kWh is saved in `data/outputs/annual_monthly/`:

- `meter_monthly_kwh_yyyy-mm.csv`: one row per meter
- `meter_monthly_long_yyyy-mm.csv`: long format for Tableau / the database
- `meter_monthly_interp_scaling_detail_yyyy-mm.csv`: how much of the month was interpolated or scaled

**Optional extra check:** `data/outputs/plots/all_meters_plots_yyyy-mm.pdf` shows every meter after the corrections. It isn't used for reviewing candidates. Skim it after the second pass if you want a final check. If you spot something new, repeat steps 3 and 4.

### Step 5: Notebook 4, interval files

Set the same `Run_Mode`, `report_month` and `var_file_name` as in notebook 1, then run all cells. See [Notebook 4](#notebook-4-interval-processing) below.

---

## 3. Annual workflow (after June ends)

The monthly runs have already reviewed July to May, so the annual run reviews **June only** and then calculates the whole fiscal year.

1. **Download the data:** follow [monthly Step 1](#step-1-download-the-data), including the Gilmore Hall swap. The export must cover the **whole fiscal year**, plus some data before July 1 and about a week after June 30.
2. **Notebook 1:** follow [monthly Steps 2 to 4](#step-2-notebook-1-first-pass-find-problems) (first pass, review, second pass), but in the Parameters cell set:

   ```python
   Run_Mode = "annual"
   FY = "fy27"                 # fy27 = Jul 2026 to Jun 2027
   review_whole_year = False   # True only if the monthly runs weren't done, or Harvest has since filled in data the monthly files didn't have
   ```

   - The review PDF is named `review_special_meters_plots_fyXX.pdf` and covers June only.
   - `all_meters_plots_fyXX.pdf` shows the whole year. Skim it after the second pass as a final check.
3. Outputs, ending in `_fyXX`:

   - `meter_annual_kwh_fyXX.csv` and `building_annual_kwh_fyXX.csv` (buildings are summed from main meters)
   - one monthly file with all 12 months
   - These are the final numbers. A month can differ a little from its monthly run, because the annual run has more data around it and any later corrections.
4. To fill the `annual_kwh` column of `data/extracts/fyXX_annual_kwh.csv`, set `Insert = True` and run the last section. The template file must already exist. The notebook lists any meters it couldn't match.
5. **Notebook 4:** follow [monthly Step 5](#step-5-notebook-4-interval-files) with `Run_Mode = "annual"` and the same `FY` and `var_file_name`.
6. **Notebook 3, square footage:** put `building_complex_sf_fyXX.csv` and `building_complex_master_sheet_fyXX.csv` in `data/extracts/`, set `FY` in the Parameters cell, and run all cells. Then check `data/outputs/sf_report_fyXX.csv` and fill in the listed complexes by hand if needed. See [Notebook 3](#notebook-3-square-footage). This step doesn't use the meter data, so it can also be done any time the files are ready.

---

## 4. Broken meter maintenance (notebook 0)

`data/extracts/running_list_broken_meters.csv` (the **broken list**) records when each meter was broken. Notebook 1 removes those readings and **doesn't review them**, so if the broken list is wrong, nothing else catches it. Notebook 0 is the tool for checking and fixing the broken list.

**When to run it** (not part of the monthly run):

- every few months, to check whether meters on the broken list are working again, or were never broken
- when a meter looks broken in the notebook 1 plots, or has stopped reporting for a long time
- when a broken-list row has the wrong start or end date

**How it works:** notebook 0 never changes the broken list until the last step. You run it **three times**, and the first parameters cell has one switch for each run:

| Run                | `clear_update_log` | `update_log_reviewed` | `commit_reviewed_changes_to_source` | What it does                                                           |
| ------------------ | -------------------- | ----------------------- | ------------------------------------- | ---------------------------------------------------------------------- |
| 1. Find problems   | `True`             | `False`               | `False`                             | Checks the broken list, makes a review PDF and an update log to edit   |
| 2. Preview changes | `False`            | `True`                | `False`                             | Applies your approved rows to a **copy** and makes a preview PDF |
| 3. Commit          | `False`            | `True`                | `True`                              | Overwrites the real broken list with the copy                          |

All files it writes are in `data/outputs/maintenance/`.

### Step 1: Pick the data file

Use a Harvest export in `data/inputs/` that covers **as much time as you have**. A longer file shows more of each meter's history, so it's easier to see when a meter broke or came back. The file from the latest monthly run works (it must already have the [Gilmore Hall swap](#step-1-download-the-data)).

### Step 2: First run (find problems)

In the first parameters cell:

```python
var_file_name = "harvest_kwh_15min_....csv"
schema = "harvest"
clear_update_log = True
update_log_reviewed = False
commit_reviewed_changes_to_source = False
```

Run all cells. The notebook stops at Section 6 with a message saying `update_log_reviewed = False`. That's expected.

It ran two checks:

- **Boundary checks:** for each broken-list row, do the start and end dates match the readings? If not, it suggests a better date.
- **Data gaps:** meters missing readings for 30+ days (`gap_min_length`) that aren't on the broken list yet.

### Step 3: Look at the review PDF

Open `maintenance_review_selected_meters.pdf`. The first page is the legend. Then:

- **One page per meter on the broken list.** The red spans are the broken periods. A magenta dashed line is a suggested new start/end date, labeled with the check that found it (table below).
- **Then the data gap pages** (purple spans): long gaps that aren't on the broken list.

For each page, decide: is the red span in the right place? Is the meter working again? Should a purple gap be added to the broken list?

| Boundary check      | What it means                                   | Suggests      |
| ------------------- | ----------------------------------------------- | ------------- |
| `start_too_late`  | readings went bad before the broken start       | earlier start |
| `start_too_early` | readings were still good after the broken start | later start   |
| `end_too_early`   | readings stayed bad after the broken end        | later end     |
| `end_too_late`    | readings were good again before the broken end  | earlier end   |
| `data_resumed`    | row has no end date, but readings came back     | an end date   |

If you want a closer look at a period, set `zoom_start` / `zoom_end` and run again (keep `clear_update_log = True`).

### Step 4: Edit the update log

Open `broken_meter_update_log.csv` (in Excel is fine, but save it as CSV). It has:

- **one row per broken-list row**, alphabetical. The `source_*` columns show the row as it is now. **Don't edit them**; the notebook uses them to find the row.
- **one row per data gap**, at the end, prefilled as `action = add`, `new_status = broken`.

Rows the boundary checks flagged are prefilled with `action = update` and the suggested date. **Nothing is applied unless `approved = 1`.** For each change you want:

| `action` | Use it to                         | Fill in                                                                                                          |
| ---------- | --------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `update` | change a broken-list row          | only the `new_*` columns you want to change (blank = keep the current value)                                   |
| `remove` | delete a row that was never right | nothing else                                                                                                     |
| `add`    | add a new broken period           | `meter_name`, `new_status`, `new_start_date`, `new_end_date` (blank = still broken), `new_description` |

Then set `approved = 1` on that row. Leave rows you don't want at `approved = 0`.

- `new_status`: `broken`, `repaired`, `under_renovation` or `no_meter`.
- Dates: `YYYY-MM-DD` or `YYYY-MM-DD HH:MM:SS` (`M/D/YYYY` also works).
- **A meter that's working again:** use `update`, set `new_end_date` and `new_status = repaired`. Don't remove the row; the broken period still happened.

Example: a meter was fixed on Aug 12, 2025 → `action = update`, `new_end_date = 2025-08-12`, `new_status = repaired`, `approved = 1`.

### Step 5: Second run (preview)

```python
clear_update_log = False      # important: True would delete your edits
update_log_reviewed = True
commit_reviewed_changes_to_source = False
```

Run all cells. This applies your approved rows to a **copy** (`running_list_broken_meters_reviewed_copy.csv`) and makes `maintenance_approved_changes_preview.pdf`, with one page per changed meter showing the new broken periods. The real broken list is still unchanged.

Check the preview PDF. If something is wrong, fix the update log and run this step again.

### Step 6: Third run (commit)

```python
commit_reviewed_changes_to_source = True
```

Run all cells. `running_list_broken_meters.csv` is overwritten with the reviewed copy. **Then set `commit_reviewed_changes_to_source` back to `False`**, so a later run can't overwrite it by accident.

### Step 7: Do you need to rerun notebook 1?

Usually not. Notebook 1 copies the broken list into the master sheet at the start of every run, so the **next** monthly run uses your changes automatically.

Rerun notebook 1 (then notebook 4) right away only if the change affects a month that was **already reported** and you need corrected numbers for it. Set `report_month` to that month. The annual run recalculates all 12 months with the latest broken list anyway.

---

## 5. Notebook details

### Notebook 1: kWh end points

**What it does:** kWh = end reading − start reading of each meter's cumulative counter over the month or fiscal year. Before that, it applies all corrections and finds new problems.

**Main settings (Section 1):**

| Setting                                            | Meaning                                                                                                                                                                                                                                                                                                  |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Checked`                                        | `False` stops after the review plots. `True` runs to the end.                                                                                                                                                                                                                                        |
| `Clear_Candidates`                               | `True` on the first pass (fresh candidate file). `False` on the second pass (keeps your approvals).                                                                                                                                                                                                  |
| `Run_Mode`                                       | `"monthly"` or `"annual"`                                                                                                                                                                                                                                                                            |
| `report_month` / `FY`                          | the month (`"2026-11"`) or fiscal year (`"fy27"`)                                                                                                                                                                                                                                                    |
| `review_whole_year`                              | annual runs only, reviews all 12 months instead of June                                                                                                                                                                                                                                                  |
| `Insert`                                         | annual runs only, fills `fyXX_annual_kwh.csv`                                                                                                                                                                                                                                                          |
| `var_file_name`                                  | the input file in `data/inputs/`                                                                                                                                                                                                                                                                       |
| `schema`                                         | `"harvest"` (or `"aurora"` for older Aurora files)                                                                                                                                                                                                                                                   |
| `plot_pad_days_before` / `plot_pad_days_after` | days shown before/after the reviewed period in both plot PDFs (default 14). Raise `plot_pad_days_before` (e.g. 60) to see months you already ran. Limited by how far back the data file goes. A longer look-back can add review pages for meters with broken or stuck periods in those earlier months. |

**Data cleaning thresholds (second parameters cell, change rarely):**

| Setting                         | Default     | Meaning                                                                                                                    |
| ------------------------------- | ----------- | -------------------------------------------------------------------------------------------------------------------------- |
| `monthly_min_valid_fraction`  | `0.50`    | A month needs at least this fraction covered by valid readings before it can be scaled. Otherwise it is N/A.               |
| `valid_len`                   | `5*30*96` | Readings (about 5 months) a meter needs before its annual value can be scaled. Otherwise it is N/A.                        |
| `recovered_drop_max_readings` | `4`       | A counter drop that recovers within this many timestamps (4 = 1 hour) is auto-removed. Longer dips go to review.           |
| `r2_threshold`                | `0.9`     | R² below this flags a meter as a special meter for review.                                                                |
| `restarts_thres`              | `5`       | More restarts than this in the report range makes the meter's kWh N/A.                                                     |
| `stuck_run_threshold`         | `50`      | This many identical readings in a row is a stuck run. Stuck runs are auto-removed without review (gray dots in the plots). |
| `meters_excluded`             |             | Meters left out entirely: buildings with PV, plus Student Health (its data is in vitality_v5).                             |

The same cell has the file paths and `reading_interval = '15min'`, which don't need changing. `valid_len` and `recovered_drop_max_readings` count 15-minute readings, so update them too if the data interval ever changes.

**How missing data is handled:**

- **Interpolate (default):** a gap inside the data is filled with a straight line between the readings on either side. No usage is lost.
- **Scale:** only for time with no valid reading on one side (missing month start or end, stuck edge, restart). Scaling needs enough data (5 months for annual, 50% of the month for monthly). Otherwise the result is **N/A (blank)**.
- `pct_interpolated` / `pct_scaled` in the detail files are decimal fractions (0.123 = 12.3%).

**Files you edit by hand:** `special_meter_candidates.csv` (`solution` and `approved`). To undo a correction, delete its row from `special_meters_corrections_master_sheet.csv`. To change a broken-meter period, use notebook 0, not the master sheet: broken-list rows in the master sheet are rebuilt from the broken list every run.

### Notebook 0: meter maintenance

**How to run:** see [section 4, Broken meter maintenance](#4-broken-meter-maintenance-notebook-0) for the step-by-step.

**Main settings (first parameters cell):**

| Setting                               | Meaning                                                                                         |
| ------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `var_file_name` / `schema`        | the input file in `data/inputs/` and its schema (`"harvest"` or `"aurora_v4"`)            |
| `clear_update_log`                  | `True` deletes and rebuilds the update log (your edits are lost). `False` keeps your edits. |
| `update_log_reviewed`               | `True` applies the approved log rows to the reviewed copy and makes the preview PDF.          |
| `commit_reviewed_changes_to_source` | `True` overwrites `running_list_broken_meters.csv`. Set it back to `False` afterwards.    |
| `review_all_broken_status_meters`   | `True` reviews every meter on the broken list. `False` reviews only `meters_to_review`.   |
| `meters_to_review`                  | manual list of meters, used only when `review_all_broken_status_meters = False`               |
| `zoom_start` / `zoom_end`         | optional plot zoom, e.g. `"2025-08-01 00:00:00"`. Leave both `None` for the whole file.     |

**Thresholds (second parameters cell, change rarely):**

| Setting                      | Default   | Meaning                                                                                                            |
| ---------------------------- | --------- | ------------------------------------------------------------------------------------------------------------------ |
| `boundary_min_gap`         | `"1D"`  | A bad or good stretch at a broken row's start/end must be at least this long to be flagged.                        |
| `boundary_min_flat_run`    | `"1D"`  | Identical readings for this long count as stuck (bad) in the boundary checks.                                      |
| `boundary_max_restarts`    | `5`     | Meters with more restarts than this are skipped by the boundary checks (same as `restarts_thres` in notebook 1). |
| `gap_min_length`           | `"30D"` | Missing stretches at least this long are flagged as data gaps.                                                     |
| `gap_merge_within`         | `"1D"`  | Missing stretches closer together than this are merged into one gap.                                               |
| `gap_min_missing_fraction` | `0.9`   | A merged gap must still be at least this fraction missing.                                                         |
| `meters_excluded`          |           | Meters left out: buildings with PV, plus Student Health.                                                           |

The same cell has the file paths and `reading_interval = '15min'`, which don't need changing.

### Notebook 3: square footage

**When:** once a year, in the [annual workflow](#3-annual-workflow-after-june-ends), once the square footage file and master sheet for the fiscal year are ready. It reads no meter data, so it works the same for Harvest and Aurora and doesn't depend on notebooks 1 or 4.

**Settings (Parameters cell):**

| Setting               | Default                 | What it does                                                                                                      |
| --------------------- | ----------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `FY`                  | `"fy25"`                | Fiscal year of both input files (`fy26` = Jul 2025 to Jun 2026).                                                   |
| `sf_col`              | `"building_complex_sf"` | Master sheet column the square footage is written into. Added if it doesn't exist yet.                            |
| `extra_header_rows`   | `0`                     | Lines above the column-name row in the master sheet CSV. They are kept as they are when the file is saved.        |

**Inputs (`data/extracts/`):**

- `building_complex_sf_fyXX.csv`: one row per building complex, with `building_complex_id`, `building_complex_name`, `count bldgs` (buildings in the complex), `count sf` (buildings that have a square footage) and `sum` (total square footage)
- `building_complex_master_sheet_fyXX.csv`: the master sheet, with a `building_complex_id` column

**What it does:** for each complex where **every** building has a square footage (`count bldgs == count sf`), it writes `sum` into the `sf_col` column of the master sheet, matched on `building_complex_id`. Complexes with some buildings missing square footage are skipped, because their total would be too low. The master sheet is edited in place with no backup. Only `sf_col` changes; the other columns are saved exactly as read. Rerunning is safe.

**Output:** `data/outputs/sf_report_fyXX.csv` lists the complexes that weren't filled in, with a `reason` column:

- `count_mismatch`: some buildings in the complex have no square footage
- `id_not_found`: the ID is in the square footage file but not in the master sheet

### Notebook 4: interval processing

**When:** after notebook 1 for the same month or year, using the same settings.

**Settings:** the first parameters cell takes the same `Run_Mode`, `report_month` / `FY`, `var_file_name` and `schema` as notebook 1. The second cell has `r2_threshold` and `stuck_run_threshold`. Keep them the same as notebook 1. They only label the special-meters reference table, because the corrections come from notebook 1's master sheet.

**What it does:** applies the notebook 1 master sheet, fills gaps by interpolation, and calculates the 15-minute interval kWh. There is no review stop, because the review was done in notebook 1. If the plots show a problem, fix it through notebook 1, then rerun notebook 1 and notebook 4.

**Outputs (`data/outputs/4/`):**

- `kwh_harvest_interpolated_yyyy-mm.csv`: readings with `is_interpolated` and `is_missing` flags (for uploading)
- `kwh_harvest_interval_yyyy-mm.csv`: 15-minute interval kWh (for uploading)
- `delta_kwh_yyyy-mm.csv`: interval kWh in wide format (for energy_disagg)
- `kwh_harvest_monthly_interval_yyyy-mm.csv`: monthly kWh check (notebook 1 has the official numbers)
- Plots in `data/outputs/plots/4/`. The monthly bar chart PDF is made in annual runs only.

### Notebook 5: data file helpers

**When:** while preparing the input file in [monthly Step 1](#step-1-download-the-data), before running any other notebook. Each cell is separate: edit the file names at its top and run only the cell you need. The cells read and write files in `data/inputs/`.

| Cell                                          | Use it when                                                                                        | Set at the top of the cell                                                                              | Output                                                                                                                                                                      |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Combine two overlapping exports**     | one Harvest export can't cover the whole period, so you downloaded two                             | `old_file`, `new_file`; optional `start_time` / `end_time` to trim (`None` = keep everything) | a new file `harvest_kwh_15min_YYMMDD-YYMMDD.csv` named after its dates. Where the two overlap, the newer file's rows are kept.                                            |
| **Check a file's date range**           | you want to confirm a file covers the month or year before running (or notebook 1 says it doesn't) | `var_file`                                                                                            | prints the first and last timestamp                                                                                                                                         |
| **Fill start-of-year data from Aurora** | Harvest data starts at 2025-07-23, so FY26 is missing July 1–23                                   | `harvest_file`, `aurora_file`, `fy_start`                                                         | a new file with Aurora readings added before Harvest's first timestamp. Aurora's stuck readings are left out. It lists meters Aurora had no data for. Only needed for FY26. |
| **Gilmore Hall swap**                   | **every new Harvest export** (see [Step 1](#step-1-download-the-data))                        | `harvest_files`: only the new file(s)                                                                 | overwrites the file in place. **Run it once per file**; a second run swaps the names back.                                                                            |

**Order matters:** do the Gilmore swap on each new export **as soon as you download it**, before combining it with another file. A combined file mixes swapped and unswapped rows, and swapping it again would undo the old rows' fix.

---

## 6. Common problems

| Problem                                                   | Fix                                                                                                                                             |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| "The data file covers ... but the report range is ..."    | The input file doesn't cover the whole month or year. Download a longer export, or combine two with [notebook 5](#notebook-5-data-file-helpers). |
| Approved candidate rows disappeared without being applied | `Clear_Candidates` was `True` on the second pass. Approve them again and run with `Clear_Candidates = False`.                             |
| A month is N/A (blank)                                    | Not enough valid data to calculate it. The detail file and review PDF show why. A meter with more than 5 restarts is also N/A.                  |
| A correction was wrong                                    | Delete its row from `special_meters_corrections_master_sheet.csv` and rerun notebook 1.                                                       |
| A broken meter is working again                           | Notebook 0: give it an end date and status `repaired`. The next notebook 1 run picks it up.                                                   |
| "Note: only N day(s) of data after the report range"      | Gaps at the month end may be scaled instead of interpolated. Download data further past the month end if you can.                               |
| Notebook 0 apply step errors on a row                     | The `source_*` columns were edited or don't match exactly one row of the broken list. Don't edit those columns.                               |

---

## 7. Other notebooks

- `2.kw_sum.ipynb`: **Aurora only. Don't use it for Harvest.** Older Aurora kW-based annual kWh (sum of kW/4). Not part of the monthly workflow. Harvest's kW is calculated from its kWh meter readings and has the same data gaps, so notebook 1 already covers those meters.
- `3.sf_report.ipynb`: annual square footage step. See [Notebook 3](#notebook-3-square-footage).
- `5.extra.ipynb`: data file helpers (combine exports, check a file's date range, fill from Aurora, Gilmore swap). See [Notebook 5](#notebook-5-data-file-helpers).
