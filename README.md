# eClimber Pilot Study Analysis

Python code for my Master's thesis: Assistive Load and Muscle Demand During Supported Climbing.

## Repository structure

The repository contains two independent analysis areas:

```text
common/       shared path and participant-ID helpers
emg_force/    EMG and force loading, processing, synchronisation, and plots
usability/    Word questionnaire extraction and overview exports
tests/        small automated checks for shared and questionnaire logic
```

### EMG/force script overview

| Script/module | Role |
|---|---|
| `emg_force/cli.py` | Main manual-first workflow and final output generation |
| `emg_force/manual_synchronisation.py` | Interactive EMG/force cropping, window selection, peak/dip detection, and report creation |
| `emg_force/io.py` | Loads and pairs EMG/force files by participant, direction, and BWS |
| `emg_force/emg_processing.py` | EMG filtering, rectification, windowed envelope, RMS, and iEMG calculations |
| `emg_force/synchronisation.py` | Detects events inside user-selected windows and applies saved manual synchronization reports |
| `emg_force/plotting.py` | Final synchronized HTML plots and event/window markers |
| `emg_force/output_calculations.py` | Availability and EMG summary CSV tables |
| `emg_force/raw_data_viewer.py` | Separate raw-data inspection tool; not part of the main workflow |
| `emg_force/config.py` | Central analysis settings and channel labels |

The main workflow is manual by design. The old fixed-window automatic
synchronization function has been removed from the active code.

There is intentionally no `pyproject.toml`. Install the packages listed in
`requirements.txt` in the active Python environment.

## EMG and force analysis

The EMG/force code:

1. Loads surface EMG data (`.c3d`) and eClimber force data (`.csv`);
2. pre-processes the EMG (filtering, rectification, smoothing);
3. aligns EMG and force data using synchronization peaks or manually selected
   climbing-window starts;
4. plots EMG and force for each condition; and
5. calculates summary outcomes.

Run the main workflow with:

```text
python -m emg_force.cli
```

The main workflow always uses the interactive manual crop and synchronisation
process. If a saved manual report already exists, the workflow asks whether it
should be reused. Otherwise it opens the manual interface:

```text
python -m emg_force.cli
```

The manual workflow is divided into two separate browser stages. Stage 1 walks
through every available paired direction/BWS condition in order. The user adjusts the
independently zoomable EMG and force/position plots, then presses “Save this
condition and go to next”; pressing it with the full range selected saves the
full recording. Previously saved ranges are reloaded when returning to a
condition. Conditions for which one raw file is absent are reported in the
availability table but are not included in the workflow count. After Stage 1 is
complete, Stage 2 loads only those saved crop files and walks through the same
available conditions for EMG peak-window and force-position dip-window
selection. Each condition can either use “Save windows, detect peaks/dips, and
show alignment” for the existing peak-based synchronization, or use “Use selected climbing
windows — no peak detection” when the synchronization pulses are missing. The
manual option aligns the start of the selected force climbing window with the
start of the selected EMG climbing window and uses the overlap of the two
selected windows as the common climbing window. Each synchronization is saved with “Save
synchronization and go to next”.

After synchronization, the green shaded calculation window is shown in both
the EMG and force/position plots. It starts one second after the final
synchronization valley. For vertical trials it ends at the post-synchronization
global position maximum; for horizontal trials it ends at a sustained return
toward the baseline around the final valley. For horizontal trials, click the
desired endpoint on the position plot, or use the horizontal endpoint slider,
to replace only the automatically detected end while keeping the start fixed.

If a condition does not contain enough synchronization peaks or position
events, the synchronization interface enables `Skip — peaks not detected;
return later`. This saves the selected windows and a checkpoint stating that
the data are available but not yet synchronized, then advances to the next
condition. Successful synchronizations remain saved. Rerunning the main
workflow reuses all saved crops and synchronization results and opens the
unfinished conditions again; the final `sync_report_P##.csv` marks skipped
conditions as `synchronised=False` with the reason “Data available but not yet
synchronized”.

Final plots add a note for every condition that used manual climbing-window
synchronization: “Climbing window selected manually without peak detection”.

The intermediate files are kept separately: cropped signals are stored in
`output/summaries/manual_crops/P##/`, selected detection windows in
`manual_detection_windows_P##.csv`, and successful synchronization results in
`manual_sync_report_P##.csv`. A complete existing manual synchronization report
is checked before processing starts; the workflow asks whether it should be
reused.

To open the manual interface independently:

```text
python -m emg_force.manual_synchronisation --data /path/to/data --participant 3
```

To explicitly reuse a saved manual report in the main workflow:

```text
python -m emg_force.cli --manual-sync-report /path/to/output/manual_sync_report_P03.csv
```

There is no automatic synchronization fallback in the main workflow.

After the synchronized climbing windows are applied, the workflow retains the
raw windowed EMG outcomes and also calculates paper-style normalized outcomes.
The outputs include side-specific and bilateral mean envelope amplitude, RMS,
and integrated EMG, as well as biceps-triceps CCI. Force outcomes use the
`Force Actual__N` column, converts the exported measured values to N with the
configured scale factor, and reads nominal target settings in kilograms from
`Force/Nominal_Forces.xlsx`; those settings are converted with the protocol's
10 N/kg factor. The force summary includes mean force, actual/nominal ratio,
SD, SD as a percentage of nominal force, CV, peak force, and RMSE.

The additional summary files are written under `output/summaries/`:

- `emg_outcomes_P##.csv` — raw and normalized EMG outcomes for left, right, and bilateral values;
- `cci_outcomes_P##.csv` — left, right, and bilateral biceps-triceps CCI; and
- `force_outcomes_P##.csv` — target lookup, force-delivery outcomes, and climbing-window start, end, and duration.

<<<<<<< Updated upstream
=======
To create a pooled Excel workbook comparing the automatic and manual windows,
run:

~~~text
python -m emg_force.comparison_workbook \
  --source /path/to/Data_Analysis/output_manual_window_comparison/bilateral_comparison_tables \
  --output /path/to/Data_Analysis/output_manual_window_comparison/bilateral_comparison_tables/Comparison_manual_vs_automatic_summary.xlsx
~~~

The new workbook leaves existing workbooks untouched and contains pooled
participant/condition sheets for window length, normalized mean envelope,
normalized iEMG, raw RMS, their summaries, and normalization references. The
window-length sheet is ordered by condition, BWS level (25, 50, then 75), and
participant and contains only the manual-versus-automatic percentage difference
for the climbing-window length. Its summary sheet reports the mean, median,
minimum, and maximum percentage difference for each condition, pooling all BWS
levels and participants. The EMG detail
sheets are ordered by condition, BWS level, muscle, and participant, and show
only the manual-versus-automatic percentage difference. Their summary sheets
report percentage-difference statistics across participants. The envelope and
RMS summaries pool directions and BWS levels within each muscle, while the iEMG
summary reports horizontal and vertical separately within each muscle, pooling
BWS levels. Each run of the comparison command also regenerates
`window_length_percentage_difference_scatter.html` and
`normalized_envelope_percentage_difference_scatter.html` in the same
comparison folder. The normalized-envelope file contains one panel per muscle
with ±5% dashed reference lines and a 0% reference line. Separate
`normalized_iemg_percentage_difference_scatter.html` and
`raw_rms_percentage_difference_scatter.html` files are also regenerated with
one panel per muscle and the same ±5%/0% reference lines.
P05, P03 horizontal BWS 75%, P03 vertical BWS 25%, P04 horizontal BWS 50%,
and P04 vertical BWS 25% observations are excluded from pooled summaries and
plots; P03 horizontal BWS 25% is retained. The detailed participant-level
sheets retain the available observations. The
envelope, iEMG, and RMS summary sheets also report the number of included
percentage-difference values outside the −5% to +5% interval for each muscle
summary row, together with the percentage that count represents of the row's
total measurements.

Final interactive figures are separated by modality under `output/plots/`:

- `final_emg/` contains one EMG/CCI HTML figure per direction and participant;
- `final_force/` contains one force summary HTML figure per participant plus `force_summary_all_participants.html`; each figure uses target-attainment dots, mean force versus nominal force with SD, and condition-level CV dots.

>>>>>>> Stashed changes
The paper-style four-panel EMG activation figure can be rebuilt from the saved
outcome summaries without rerunning the analysis windows:

```bash
.venv/bin/python -m emg_force.paper_figure \
  --summaries /path/to/Data_Analysis/Output/summaries \
  --output paper_figures/figure4_emg_activation_P01_P02.html
```

The figure uses bilateral mean normalized envelope amplitude. Filled markers
show vertical climbing and open markers show horizontal climbing; black lines
are P01 and grey lines are P02.

### Optional manual climbing-window comparison

To test whether the automatically calculated climbing windows affect the
results, first complete the normal workflow so that the automatic
`manual_sync_report_P##.csv` exists. Then run:

```bash
python -m emg_force.manual_window_review --participant 3
```

This optional branch keeps the automatic EMG peak/force-valley detections and
their force offset fixed, but lets you select the climbing-window start and
end manually in the EMG plot; the same synchronized start and duration are
transferred to the force/position signal. It writes a
separate `manual_climbing_window_review_P##.csv` plus automatic/manual outcome
and comparison tables under `output_manual_window_comparison/summaries/`; the
automatic report and crops are read from `output/` and are not overwritten.
After all conditions are saved, it also writes the same final interactive HTML
plots as the main workflow under
`output_manual_window_comparison/plots/final/`, but using the manual-window
outcomes. If the participant already has a manual-review report, its saved
windows are detected at startup and the program asks whether to reuse them and
run the remaining calculations/plots or reopen the review interface. Saving a
condition again replaces only that condition's previous manual window.
Conditions that were synchronized manually without peak detection in the
automatic workflow inherit their saved automatic climbing window here; no
synchronization peaks are expected for those conditions. Conditions that were
skipped in the automatic workflow are listed as warnings and omitted from this
secondary review until they are synchronized.
The default manual start is exactly the synchronized final peak/dip. For
vertical trials, the default end is the post-start maximum of the position
signal; for horizontal trials, the default duration is 20 seconds. The single
range selector remains editable.

After the manual-window workflow successfully calculates both automatic and
manual outcome tables, it automatically refreshes the bilateral comparison
table for that participant. Rerunning the workflow overwrites the participant
table with the updated results.

For a manual refresh or a separate data folder, run:

~~~text
python -m emg_force.analyze_window_comparison \
  --source-summaries /path/to/Data_Analysis/output_manual_window_comparison/summaries \
  --output /path/to/Data_Analysis/output_manual_window_comparison/bilateral_comparison_tables
~~~

This creates two files per participant:
normalization_references_P##.csv contains one row per muscle with the
automatic/manual normalization references and over-5-percent flags, while
bilateral_outcomes_P##.csv contains one row per direction, BWS level, and
muscle with bilateral raw and normalized mean-envelope, iEMG, and RMS values,
window durations, and signed, absolute, and percentage differences.

The raw-data viewer can be run with:

```text
python -m emg_force.raw_data_viewer
```

## Study conditions

- Modality: vertical (top-rope) and horizontal (lateral bouldering)
- BWS levels: 25%, 50%, 75% of body weight (if feasible with patient)
- EMG: biceps brachii, triceps, supraspinatus, flexor carpi ulnaris, erector spinae
- No MVC normalization

## Usability questionnaires

Questionnaire documents are read from a folder whose name contains
`Usability` and `questionnaire`, for example `Usability_questionnaire`.
The extractor reads Word tables, legacy checkbox fields, text fields, and
visible remarks. It ignores the U1–U4 research-question box.

Section E is reported with `Bemerkungen`, consistently with the other
questionnaire sections. The final `Generelle Bemerkungen` field is kept
separately.

The main data folder is configured once in `common/paths.py`, so it is used
automatically:

```text
python -m usability.cli
```

For one participant only:

```text
python -m usability.cli --participant 2
```

Participant-specific outputs are saved under `output/usability_questionnaire/P02/`.
Run the command without `--participant` to rebuild the aggregate workbook with
all questionnaire documents.

The optional `--data /path/to/Data` argument can override the configured path
when running the repository on another computer.

Questionnaire outputs are written separately to `output/usability_questionnaire/`:

The overview and Excel workbook always contain rows for `A_Bemerkungen` through
`F_Bemerkungen`, followed by `Generelle Bemerkungen`, even when a participant
left one of those fields empty.

- `usability_questionnaire_overview.csv`: one row per question/condition and one column per participant;
- `usability_questionnaire_long.csv`: one answer per row, suitable for further analysis;
- `usability_questionnaire_readout.txt`: readable participant-by-participant summary;
- `usability_questionnaire_warnings.csv`: missing or unusual fields; and
- `usability_questionnaire_overview.xlsx`: Excel workbook, regenerated from all questionnaire documents on every run. `openpyxl` is used for formatting when available; a basic workbook is also created without it.

All generated output is organized into two folders:

```text
output/
├── plots/
│   ├── raw/     raw-data HTML figures
│   └── final/   processed EMG/force HTML figures
├── summaries/   EMG/force CSV, text, and synchronization outputs
└── usability_questionnaire/  questionnaire CSV, Excel, and text outputs
```

## Tests

Tests do not run automatically during analysis. Run them when checking the
refactored code or after changing the questionnaire reader:

```text
python -m unittest discover -s tests
```

## Data

Data files are not part of this repository because they contain participant
data. Pass the data path on the command line when running an analysis.

## Author

Aline Vandebroek, 2026
