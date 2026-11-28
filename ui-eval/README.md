# COLESION-AI // Formative Evaluation Workplace (`ui-eval`)

Evaluation Study Dashboard for the COLESION-AI bachelor thesis project.

## Quickstart

```bash
cd ui-eval
./run.sh
```

Launches the Evaluation Study workplace at **http://localhost:8001/**.

---

## Architecture & Differences from Data Explorer (`ui`)

While the original `ui` was designed as an exploratory visualizer, `ui-eval` operationalizes the **controlled experimental evaluation setup** specified in `concepts/experiment_setup_concept.md`:

1. **Participant Registration, System Briefing & Skip-Tutorial Option (Modal on Start):**
   * Prompts for Participant ID / Run Name (e.g., `Dr_Muster_Run1`) and lets you choose the local save file via the browser File System Access API (plus automatic server backup in `ui-eval/results/`).
   * Detects unfinished sessions via `localStorage` / IndexedDB and offers **Resume Session** (restoring exact shuffled case order, trials, telemetry, and local file target) or **Discard & Start New Run**.
   * Introduces **AI Capabilities, the 4-Stage Process, and Known Limits** (dynamically loaded validation accuracy ~75%, ~25% error rate, subgroup warnings, and OOD refusal gate).
   * Allows starting the **Onboarding Tutorial (4 Cases)** or clicking **Skip Tutorial → Start Study (24 Cases)** to jump straight into the study cases.

2. **The 4 Decision Stages per Case:**
   * **Stage 0 (Solo Baseline):**
     * High-resolution dermoscopy image & clinical metadata only.
     * All AI displays, probability bars, heatmaps, and twin references are blocked (Option `8` is also locked).
     * User selects an unassisted initial diagnosis via keys `1`–`7` (changeable) and confirms it with `Enter`; only the confirmed choice is recorded (number of changes logged as `initial_selection_changes`).
     * Records unassisted hypothesis $y_{H,\text{init}}$ and initial latency $t_{\text{init}}$.
   * **Stage 1 (AI Forecast Reveal):**
     * AI forecast and temperature-calibrated probabilities are unveiled (or refused on OOD).
     * Grad-CAM Saliency Heatmap (`Q`/`E` slider) and Precedent Twins (`Hold W`, or Nearest Twins on OOD) become unlocked for inspection.
     * Subgroup slice alerts (e.g. `Head and neck` sensitivity warnings) and OOD alerts trigger if applicable; OOD alerts also unlock Option `8` (*Inconclusive / Biopsy*).
   * **Stage 2 (Decision Deliberation & Shift):**
     * Side-by-side comparison between initial choice $y_{H,\text{init}}$ and AI recommendation $y_{ML}$ (or `Refused (OOD)`).
     * User deliberates and can maintain or shift their decision (`1`–`7`, or `8` on OOD warnings only).
     * User locks decision with `Enter`.
   * **Stage 3 (Case Sign-Off):**
     * Case is frozen (`SIGNED OFF & LOCKED`). Diagnosis buttons disabled.
     * Press `Enter` or `D` to proceed to the next case.

3. **Onboarding Tutorial (4 Cases with Keyboard Walkthrough & Guided Toolbox Exploration):**
   * **First-Moment Controls Walkthrough:** Immediately on Tutorial Case 1, a dedicated hotkey overview explains all workplace controls (`1`–`7`, `8`, `Q`/`E`, `W`, `Enter`, `A`/`D`).
   * **Interactive Case 1 Coachmarks:** Non-blocking onscreen popups spotlight and prompt the user to explore the **Grad-CAM Heatmap** (`Q`/`E`) and **Precedent Twins** (`W`) during Stage 1/2, then briefly highlight the **top-right 4-stage pipeline** (`0: Solo` to `3: Lock`) right after closing Twins.
   * **T1 (Routine Concordance, e.g. `ISIC_0034533`):** ML Correct routine concordance with high confidence margin.
   * **T2 (Critical AI Error, e.g. `ISIC_0034584`):** Critical ML error (e.g., Melanoma misclassified as Nevus) - tests protection against Automation Bias.
   * **T3 (Close Rivalry, e.g. `ISIC_0034527`):** Close rivalry ($\Delta < 20\%$) - practicing twin comparison.
   * **T4 (OOD Gate, e.g. `ISIC_0034814`):** Out-of-Distribution ($d_{10} > \tau_{95}$) - practicing the OOD warning state where clinicians can either commit to a diagnosis (`1`–`7`) or select Option `8` (*Inconclusive / Biopsy*, selectable on OOD warnings only).
   * A concise, minimal post-case takeaway modal appears after each tutorial case.

4. **Curated Evaluation Study (24 `holdout` Cases, Randomized Order):**
   * Stratified to match the empirical `holdout` distribution across all 7 classes (`14 nv`, `3 bkl`, `3 mel`, `1 bcc`, `1 df`, `1 akiec`, `1 vasc`; `5` malignant/premalignant vs. `19` benign), **22 In-Distribution** cases (`17/22 = 77.3%` model accuracy, `2` `Head and neck` subgroup slice warnings, `4` close rivalries $\Delta < 20\%$) and **2 Epistemic OOD probes** (`8.3%`), presented in randomized Fisher-Yates order per run (`study_case_order` logged).
   * Strategically balances routine fast-paths, subtle AI-aid cases, critical AI errors (`6/24` overall = `75.0%` overall accuracy), close differential rivalries, subgroup slice alerts, and OOD refusal probes.

5. **Granular Telemetry & Incremental Auto-Export:**
   * Every keystroke (`keydown` incl. repeat, `keyup`), UI click, heatmap opacity change, twin open/close event, timestamp, and inter-event latency ($\Delta t$) is tracked.
   * Live dwell times on heatmaps (`dwell_heatmap_ms`) and precedent twins (`dwell_twins_ms`) plus split stage latencies (`t_init_ms`, `t_stage1_ms`, `t_stage2_ms`) are recorded per trial.
   * After **every** completed case (Tutorial & Study), results are saved incrementally to the chosen local file and atomically (`tempfile` + `os.replace`) to `ui-eval/results/colesion_study_<run_id>_<stamp>_<uuid>.json` (`status: "in_progress"` → `"completed"`).
   * On study completion, summary KPIs are computed separately for **In-Distribution** (Solo Accuracy $P_H$, Model Accuracy $P_{ML}$, Team Accuracy $P_{\text{Team}}$, Complementary Team Performance $\Delta P$, Synergy Ratio $SR$, and the $4 \times 2$ *Two-Stage Decision Transition Matrix*) and **Out-of-Distribution** (*Epistemic Refusal Probes* via Option `8`).

---

## Key Controls

| Hotkey | Action |
| :--- | :--- |
| `1`–`7` | Select Diagnosis (`mel`, `nv`, `bcc`, `akiec`, `bkl`, `df`, `vasc`) |
| `8` | Select `Inconclusive / Biopsy` (OOD warnings only, Stages 1–2) |
| `W` | Precedent Twins (Hold / Toggle) |
| `Q` / `E` | Decrease / Increase Grad-CAM Heatmap Opacity (&plusmn;20%) |
| `Enter` | Lock Diagnosis / Confirm Sign-Off / Advance to Next Case |
