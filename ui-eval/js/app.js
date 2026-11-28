
let currentLeftClass = null;
let currentRightClass = null;

function updateTwinsColumnHighlighting(selectedClass) {
  if (!leftPanelTwins || !rightPanelTwins) return;

  leftPanelTwins.classList.remove("column-dimmed");
  rightPanelTwins.classList.remove("column-dimmed");

  if (!selectedClass) {
    leftPanelTwins.classList.remove("column-selected");
    rightPanelTwins.classList.remove("column-selected");
    return;
  }

  if (selectedClass === currentLeftClass) {
    leftPanelTwins.classList.add("column-selected");
    rightPanelTwins.classList.remove("column-selected");
  } else if (selectedClass === currentRightClass) {
    rightPanelTwins.classList.add("column-selected");
    leftPanelTwins.classList.remove("column-selected");
  } else {
    leftPanelTwins.classList.remove("column-selected");
    rightPanelTwins.classList.remove("column-selected");
  }
}



// COLESION-AI // CLINICAL EVALUATION WORKPLACE (ui-eval)
// 4-Stage Decision Flow (Solo -> AI Reveal -> Deliberation -> Locked)
// Granular Telemetry & Keystroke Logger, Educational Onboarding Tutorial & Study

const STORAGE_KEY = "colesion_eval_session_v1";
const IDB_NAME = "colesion_eval_handles_v1";
const IDB_STORE = "handles";
const IDB_HANDLE_KEY = "active_save_file_handle";

let studyPayload = null;
let tutorialCases = [];
let rawStudyCases = [];
let studyCases = [];
let studyCaseOrder = [];
let globalMetadata = {};

let activePhase = "tutorial"; // "tutorial" | "study" | "completed"
let currentCaseIndex = 0;
let currentStage = 0; // 0: Solo, 1: AI Reveal, 2: Deliberation, 3: Locked
let participantId = "Dr_Muster_01";
const EMPTY_PARTICIPANT_PROFILE = { specialty: "", work_setting: "", board_certified: "", board_certified_since: "", years_experience: "", dermoscopy_frequency: "", ai_tool_experience: "" };
let participantProfile = { ...EMPTY_PARTICIPANT_PROFILE };
let sessionUuid = null;
let sessionStamp = null;

// Save Location & Persistence State
let localFileHandle = null;
let localFileName = null;
let userDeclinedLocalFile = false;
let saveChainPromise = Promise.resolve();

// Live case runtime state & per-phase navigation cache
let currentCase = null;
let caseState = null;
let activeCasesList = [];
let stage1AutoTimer = null;
let phaseRuntime = {
  tutorial: { states: {}, maxUnlockedIndex: 0 },
  study: { states: {}, maxUnlockedIndex: 0 }
};

// Session Telemetry Store
let keystrokeLog = [];
let lastKeyTimestamp = null;
let caseResults = []; // Saved trial records
let sessionStartTime = null;
let sessionEndTime = null;
let lastSavedIso = null;
let guidanceNoticeTimer = null;

// Tutorial Onboarding & Interactive Coachmark State
function createDefaultTutorialProgress() {
  return {
    controlsIntroDone: false,
    stage0CoachDone: false,
    heatmapCoachDone: false,
    heatmapInteracted: false,
    twinsCoachDone: false,
    twinsInteracted: false,
    pipelineCoachDone: false,
    lockCoachDone: false,
    coachDismissed: false
  };
}
let tutorialProgress = createDefaultTutorialProgress();
let currentCoachStep = null;
let activeSpotlightEls = [];

// 7 HAM10000 Diagnostic Classes + 1 OOD-Only Biopsy Deferral Choice
const DIAG_CLASSES = [
  { key: "1", id: "mel", name: "Melanoma", isMalignant: true },
  { key: "2", id: "nv", name: "Melanocytic Nevus", isMalignant: false },
  { key: "3", id: "bcc", name: "Basal Cell Carcinoma", isMalignant: true },
  { key: "4", id: "akiec", name: "Actinic Keratosis", isMalignant: true },
  { key: "5", id: "bkl", name: "Benign Keratosis", isMalignant: false },
  { key: "6", id: "df", name: "Dermatofibroma", isMalignant: false },
  { key: "7", id: "vasc", name: "Vascular Lesion", isMalignant: false },
  { key: "8", id: "inconclusive", name: "Inconclusive / Biopsy", isMalignant: false, oodOnly: true }
];

// Triple-Projection Anatomical Coordinates
const PROJECTION_COORDS = {
  "trunk": { front: { x: 50, y: 30, visible: true }, back: { x: 50, y: 30, visible: true }, side: { x: 50, y: 30, visible: true } },
  "upper extremity": { front: { x: 18, y: 33, visible: true }, back: { x: 18, y: 33, visible: true }, side: { x: 50, y: 33, visible: true } },
  "lower extremity": { front: { x: 38, y: 70, visible: true }, back: { x: 38, y: 70, visible: true }, side: { x: 62, y: 70, visible: true } },
  "head and neck": { front: { x: 50, y: 8, visible: true }, back: { x: 50, y: 8, visible: true }, side: { x: 49, y: 8, visible: true } },
  "head / neck": { front: { x: 50, y: 8, visible: true }, back: { x: 50, y: 8, visible: true }, side: { x: 49, y: 8, visible: true } },
  "face / scalp": { front: { x: 50, y: 8, visible: true }, back: { x: 50, y: 8, visible: true }, side: { x: 49, y: 8, visible: true } },
  "face": { front: { x: 50, y: 8, visible: true }, back: { x: 50, y: 8, visible: true }, side: { x: 49, y: 8, visible: true } },
  "anogenital region": { front: { x: 50, y: 49, visible: true }, back: { x: 50, y: 49, visible: true }, side: { x: 57, y: 49, visible: true } },
  "back": { front: null, back: { x: 50, y: 28, visible: true }, side: { x: 45, y: 28, visible: true } },
  "abdomen": { front: { x: 50, y: 38, visible: true }, back: null, side: { x: 35, y: 38, visible: true } },
  "chest": { front: { x: 50, y: 24, visible: true }, back: null, side: { x: 35, y: 24, visible: true } }
};

// Dwell timer
let dwellTimerInterval = null;
let isWHeld = false;
let twinOpenTimestamp = null;
let heatmapOpenTimestamp = null;

// DOM Elements
const prevCaseBtn = document.getElementById("prevCaseBtn");
const nextCaseBtn = document.getElementById("nextCaseBtn");
const caseCounterEl = document.getElementById("caseCounter");
const specimenIdEl = document.getElementById("specimenId");
const pSpecimenIdEl = document.getElementById("pSpecimenId");
const studyPhaseBadgeEl = document.getElementById("studyPhaseBadge");
const participantBadgeEl = document.getElementById("participantBadge");
const topMlAccuracyDisplayEl = document.getElementById("topMlAccuracyDisplay");
const saveStatusBadge = document.getElementById("saveStatusBadge");
const saveStatusText = document.getElementById("saveStatusText");
const caseLockStatusEl = document.getElementById("caseLockStatus");
const lockStatusTextEl = document.getElementById("lockStatusText");

// Pipeline pills
const stagePipeline = document.getElementById("stagePipeline");
const pillStage0 = document.getElementById("pillStage0");
const pillStage1 = document.getElementById("pillStage1");
const pillStage2 = document.getElementById("pillStage2");
const pillStage3 = document.getElementById("pillStage3");

// Guidance Banner
const stageGuidanceTag = document.getElementById("stageGuidanceTag");
const stageGuidanceText = document.getElementById("stageGuidanceText");
const stageHotkeyHint = document.getElementById("stageHotkeyHint");

// Left panel
const aiConfidenceBadge = document.getElementById("aiConfidenceBadge");
const aiForecastBadgeText = document.getElementById("aiForecastBadgeText");
const aiStage0Notice = document.getElementById("aiStage0Notice");
const diagButtonsGroup = document.getElementById("diagButtonsGroup");
const oodOnlyTag = document.getElementById("oodOnlyTag");
const deliberationCard = document.getElementById("deliberationCard");
const delibShiftBadge = document.getElementById("delibShiftBadge");
const delibHumanInitial = document.getElementById("delibHumanInitial");
const delibAiForecast = document.getElementById("delibAiForecast");
const aiStatusCard = document.getElementById("aiStatusCard");
const btnCompareRival = document.getElementById("btnCompareRival");

// Center panel / Viewport
const baseImageEl = document.getElementById("baseImage");
const heatmapImageEl = document.getElementById("heatmapImage");
const heatmapSliderDock = document.getElementById("heatmapSliderDock");
const heatmapOpacitySlider = document.getElementById("heatmapOpacity");
const opacityValEl = document.getElementById("opacityVal");
const btnHeatmapDown = document.getElementById("btnHeatmapDown");
const btnHeatmapUp = document.getElementById("btnHeatmapUp");
const btnHoldWTwin = document.getElementById("btnHoldWTwin");

// Right panel
const metaSexEl = document.getElementById("metaSex");
const metaAgeEl = document.getElementById("metaAge");
const metaSiteEl = document.getElementById("metaSite");
const pinFront = document.getElementById("pinFront");
const pinBack = document.getElementById("pinBack");
const pinSide = document.getElementById("pinSide");

const sliceWarningBox = document.getElementById("sliceWarningBox");
const sliceSiteVal = document.getElementById("sliceSiteVal");
const sliceNoteVal = document.getElementById("sliceNoteVal");
const oodAlertBox = document.getElementById("oodAlertBox");

const dwellTimerBadge = document.getElementById("dwellTimerBadge");
const selectedDiagBadge = document.getElementById("selectedDiagBadge");
const btnSignOff = document.getElementById("btnSignOff");
const btnSignOffText = document.getElementById("btnSignOffText");

// Twins Panels
const leftPanelNormal = document.getElementById("leftPanelNormal");
const leftPanelTwins = document.getElementById("leftPanelTwins");
const leftTwinsCardsRow = document.getElementById("leftTwinsCardsRow");
const btnCloseTwinsLeft = document.getElementById("btnCloseTwinsLeft");
const rightPanelNormal = document.getElementById("rightPanelNormal");
const rightPanelTwins = document.getElementById("rightPanelTwins");
const rightTwinsCardsRow = document.getElementById("rightTwinsCardsRow");
const btnCloseTwinsRight = document.getElementById("btnCloseTwinsRight");

// Modals
const modalWelcome = document.getElementById("modalWelcome");
const inputParticipantId = document.getElementById("inputParticipantId");
const inputProfileSpecialty = document.getElementById("inputProfileSpecialty");
const inputProfileSetting = document.getElementById("inputProfileSetting");
const selectProfileBoard = document.getElementById("selectProfileBoard");
const inputProfileBoardSince = document.getElementById("inputProfileBoardSince");
const inputProfileYears = document.getElementById("inputProfileYears");
const selectProfileDermoscopy = document.getElementById("selectProfileDermoscopy");
const inputProfileAi = document.getElementById("inputProfileAi");
// Ordered profile fields: [payload key, element]; board_certified_since is only required when board_certified === "yes"
const PROFILE_FIELDS = [
  ["specialty", inputProfileSpecialty],
  ["work_setting", inputProfileSetting],
  ["board_certified", selectProfileBoard],
  ["board_certified_since", inputProfileBoardSince],
  ["years_experience", inputProfileYears],
  ["dermoscopy_frequency", selectProfileDermoscopy],
  ["ai_tool_experience", inputProfileAi]
];
const profileValidationMsg = document.getElementById("profileValidationMsg");
const modalProfile = document.getElementById("modalProfile");
const btnProfileBack = document.getElementById("btnProfileBack");
const btnProfileContinue = document.getElementById("btnProfileContinue");
let pendingSkipTutorial = false;
const btnStartTutorial = document.getElementById("btnStartTutorial");
const btnSkipTutorial = document.getElementById("btnSkipTutorial");
const resumeSessionBox = document.getElementById("resumeSessionBox");
const resumeSessionTimestamp = document.getElementById("resumeSessionTimestamp");
const resumeSessionDetails = document.getElementById("resumeSessionDetails");
const resumeSaveHint = document.getElementById("resumeSaveHint");
const btnResumeSession = document.getElementById("btnResumeSession");
const btnDiscardResume = document.getElementById("btnDiscardResume");
const btnChooseSaveLocation = document.getElementById("btnChooseSaveLocation");
const saveLocationStatus = document.getElementById("saveLocationStatus");

const modalKeyboardIntro = document.getElementById("modalKeyboardIntro");
const btnDismissKeyboardIntro = document.getElementById("btnDismissKeyboardIntro");

const tutorialCoachmark = document.getElementById("tutorialCoachmark");
const coachmarkArrow = document.getElementById("coachmarkArrow");
const coachmarkStepPill = document.getElementById("coachmarkStepPill");
const coachmarkTitle = document.getElementById("coachmarkTitle");
const coachmarkBody = document.getElementById("coachmarkBody");
const coachmarkStatus = document.getElementById("coachmarkStatus");
const btnCloseCoachmark = document.getElementById("btnCloseCoachmark");
const btnSkipCoachmarks = document.getElementById("btnSkipCoachmarks");
const btnNextCoachmark = document.getElementById("btnNextCoachmark");

const modalTutorialDebrief = document.getElementById("modalTutorialDebrief");
const debriefModalTitle = document.getElementById("debriefModalTitle");
const debriefPhaseBadge = document.getElementById("debriefPhaseBadge");
const debriefGroundTruth = document.getElementById("debriefGroundTruth");
const debriefAiSuggestion = document.getElementById("debriefAiSuggestion");
const debriefLessonText = document.getElementById("debriefLessonText");
const debriefYourInitial = document.getElementById("debriefYourInitial");
const debriefYourFinal = document.getElementById("debriefYourFinal");
const btnContinueDebrief = document.getElementById("btnContinueDebrief");

const modalStudyComplete = document.getElementById("modalStudyComplete");
const kpiInitialAcc = document.getElementById("kpiInitialAcc");
const kpiFinalAcc = document.getElementById("kpiFinalAcc");
const kpiAiAcc = document.getElementById("kpiAiAcc");
const kpiCtpSub = document.getElementById("kpiCtpSub");
const kpiGainAcc = document.getElementById("kpiGainAcc");
const kpiSynergyRatio = document.getElementById("kpiSynergyRatio");
const kpiDecisionShifts = document.getElementById("kpiDecisionShifts");
const kpiTransitionMatrixBody = document.getElementById("kpiTransitionMatrixBody");
const btnDownloadJson = document.getElementById("btnDownloadJson");
const btnRestartStudy = document.getElementById("btnRestartStudy");

// --- PERSISTENCE & RANDOMIZATION HELPERS ---
function isFileSystemAccessSupported() {
  return typeof window.showSaveFilePicker === "function";
}

function sanitizeFilenameToken(val, fallback = "eval_run") {
  const cleaned = String(val || "").replace(/[^a-zA-Z0-9_-]/g, "").trim();
  return cleaned || fallback;
}

function formatSessionStamp(dateObj = new Date()) {
  const pad = (n) => String(n).padStart(2, "0");
  return (
    `${dateObj.getFullYear()}${pad(dateObj.getMonth() + 1)}${pad(dateObj.getDate())}_` +
    `${pad(dateObj.getHours())}${pad(dateObj.getMinutes())}${pad(dateObj.getSeconds())}`
  );
}

function generateSessionIdentifiers() {
  sessionStartTime = Date.now();
  sessionStamp = formatSessionStamp(new Date(sessionStartTime));
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    sessionUuid = window.crypto.randomUUID().replace(/-/g, "").slice(0, 8);
  } else {
    sessionUuid = Math.random().toString(16).slice(2, 10).padEnd(8, "0");
  }
}

function shuffleArray(items) {
  const copy = items.slice();
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function assignShuffledStudyOrder(orderIds = null) {
  if (Array.isArray(orderIds) && orderIds.length > 0) {
    const byId = new Map(rawStudyCases.map((c) => [c.image_id, c]));
    const ordered = [];
    const seen = new Set();
    for (const id of orderIds) {
      if (byId.has(id) && !seen.has(id)) {
        ordered.push(byId.get(id));
        seen.add(id);
      }
    }
    for (const c of rawStudyCases) {
      if (!seen.has(c.image_id)) ordered.push(c);
    }
    studyCases = ordered;
  } else {
    studyCases = shuffleArray(rawStudyCases);
  }
  studyCaseOrder = studyCases.map((c) => c.image_id);
}

function setSaveStatusBadge(state, text) {
  if (!saveStatusBadge || !saveStatusText) return;
  saveStatusBadge.className = `save-status-badge ${state || ""}`.trim();
  saveStatusText.textContent = text;
  saveStatusBadge.title = text;
}

function updateSaveLocationStatusUI() {
  if (!saveLocationStatus) return;
  if (localFileHandle) {
    saveLocationStatus.className = "save-location-status chosen";
    saveLocationStatus.textContent = `✓ Local file: ${localFileName || localFileHandle.name} (+ Server backup in ui-eval/results/)`;
  } else if (isFileSystemAccessSupported()) {
    saveLocationStatus.className = "save-location-status";
    saveLocationStatus.innerHTML = `Default: Server backup in <code>ui-eval/results/</code> (or click to pick local file)`;
  } else {
    saveLocationStatus.className = "save-location-status";
    saveLocationStatus.innerHTML = `Automatic Server Save in <code>ui-eval/results/</code> (Browser file picker unavailable here)`;
  }
  if (btnChooseSaveLocation) {
    btnChooseSaveLocation.style.display = isFileSystemAccessSupported() ? "inline-flex" : "none";
  }
}

// IndexedDB storage for FileSystemFileHandle across page reloads
function openHandleDb() {
  return new Promise((resolve, reject) => {
    if (!window.indexedDB) {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = window.indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function saveHandleToIdb(handle) {
  try {
    const db = await openHandleDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(handle, IDB_HANDLE_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch (err) {
    console.warn("Could not store file handle in IndexedDB:", err);
  }
}

async function loadHandleFromIdb() {
  try {
    const db = await openHandleDb();
    const handle = await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(IDB_HANDLE_KEY);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return handle;
  } catch {
    return null;
  }
}

async function clearHandleFromIdb() {
  try {
    const db = await openHandleDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).delete(IDB_HANDLE_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    // Ignore
  }
}

async function chooseLocalSaveFile() {
  if (!isFileSystemAccessSupported()) return false;
  const rawName = (inputParticipantId?.value || participantId || "Dr_Muster_01").trim().replace(/\s+/g, "_");
  const cleanName = sanitizeFilenameToken(rawName, "Participant");
  const stamp = sessionStamp || formatSessionStamp();
  const suggestedName = `colesion_study_${cleanName}_${stamp}.json`;

  try {
    const handle = await window.showSaveFilePicker({
      suggestedName,
      types: [
        {
          description: "COLESION-AI Study Telemetry (JSON)",
          accept: { "application/json": [".json"] }
        }
      ]
    });
    localFileHandle = handle;
    localFileName = handle.name;
    userDeclinedLocalFile = false;
    await saveHandleToIdb(handle);
    updateSaveLocationStatusUI();
    setSaveStatusBadge("saved", `Target: ${localFileName}`);
    return true;
  } catch (err) {
    if (err && err.name === "AbortError") {
      userDeclinedLocalFile = true;
      updateSaveLocationStatusUI();
      return false;
    }
    console.warn("Save file picker failed:", err);
    return false;
  }
}

function serializePhaseRuntimeForStorage() {
  const out = {};
  for (const phaseKey of ["tutorial", "study"]) {
    const rt = phaseRuntime[phaseKey] || { states: {}, maxUnlockedIndex: 0 };
    const cleanStates = {};
    for (const [idx, st] of Object.entries(rt.states || {})) {
      if (!st) continue;
      const { caseObj, ...rest } = st;
      cleanStates[idx] = {
        ...rest,
        imageId: st.imageId || caseObj?.image_id || null
      };
    }
    out[phaseKey] = {
      maxUnlockedIndex: rt.maxUnlockedIndex || 0,
      states: cleanStates
    };
  }
  return out;
}

function saveStateToLocalStorage() {
  if (!sessionUuid) return;
  try {
    const snapshot = {
      version: 1,
      status: activePhase === "completed" ? "completed" : "in_progress",
      sessionUuid,
      sessionStamp,
      sessionStartTime,
      savedAtIso: new Date().toISOString(),
      participantId,
      participantProfile,
      activePhase,
      currentCaseIndex,
      studyCaseOrder,
      localFileName,
      tutorialProgress,
      phaseRuntime: serializePhaseRuntimeForStorage(),
      caseResults,
      keystrokeLog
    };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshot));
  } catch (err) {
    console.warn("Failed to mirror session to localStorage:", err);
  }
}

function loadSessionFromLocalStorage() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || parsed.status !== "in_progress" || !parsed.sessionUuid) return null;
    return parsed;
  } catch {
    return null;
  }
}

function clearSavedSessionState() {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore
  }
  clearHandleFromIdb();
}

// --- INITIALIZATION ---
document.addEventListener("DOMContentLoaded", () => {
  initEventListeners();
  updateSaveLocationStatusUI();
  fetchStudyData();
});

function isCaseOod(caseObj) {
  return caseObj?.ai_assessment?.ood?.is_ood === true;
}

function isOption8Allowed() {
  return Boolean(currentCase) && currentStage >= 1 && currentStage < 3 && isCaseOod(currentCase);
}

function getCaseAblation(caseObj) {
  return caseObj?.study_meta?.ablation || "full";
}

function isHeatmapAllowed(caseObj) {
  return Boolean(caseObj?.heatmap) && getCaseAblation(caseObj) !== "no_heatmap";
}

function isTwinsAllowed(caseObj) {
  return getCaseAblation(caseObj) !== "no_twins";
}

async function fetchStudyData() {
  try {
    const querySuffix = window.location.search || "";
    const res = await fetch(`/api/study/cases${querySuffix}`);
    if (!res.ok) throw new Error("Failed to load evaluation study cases");
    studyPayload = await res.json();
    tutorialCases = studyPayload.tutorial_cases || [];
    rawStudyCases = studyPayload.study_cases || [];
    assignShuffledStudyOrder();
    globalMetadata = studyPayload.metadata || {};

    if (topMlAccuracyDisplayEl && typeof globalMetadata.model_balanced_acc === "number") {
      topMlAccuracyDisplayEl.textContent = `ML Balanced Accuracy ${(globalMetadata.model_balanced_acc * 100).toFixed(1)}%`;
    }
    const welcomeBaselineBox = document.getElementById("welcomeBaselineBox");
    if (welcomeBaselineBox && typeof globalMetadata.model_balanced_acc === "number") {
      const balPct = (globalMetadata.model_balanced_acc * 100).toFixed(1);
      const balErrPct = (100 - globalMetadata.model_balanced_acc * 100).toFixed(1);
      welcomeBaselineBox.innerHTML =
        `<strong>Balanced Accuracy ${balPct}%:</strong> Averaged over the 7 classes, the AI recognizes <strong>${balPct}%</strong> of lesions correctly on validation data and misses ~<strong>${balErrPct}%</strong>. Treat every forecast as a fallible second opinion.`;
    }
    const welcomeLimitsList = document.getElementById("welcomeLimitsList");
    if (welcomeLimitsList) {
      const slices = globalMetadata.sensitive_slices || {};
      const sliceEntries = Object.entries(slices);
      const sliceHint = sliceEntries.length > 0
        ? sliceEntries.map(([name, info]) => `${name}: ${((info.acc || 0) * 100).toFixed(1)}% accuracy`).join(", ")
        : "weaker anatomical subgroups";
      welcomeLimitsList.innerHTML = `
        <li><strong>Close Rivalry (&Delta; &lt; 20%):</strong> Yellow alert when top 2 classes are close; compare Twins.</li>
        <li><strong>Subgroup Warnings:</strong> Flags weaker sites (${sliceHint}).</li>
        <li><strong>OOD (Out-of-Distribution):</strong> The model does not recognize the image (outside what it learned in training), refuses to guess, and unlocks <span class="hud-kbd">8</span> (Biopsy).</li>
      `;
    }

    logTelemetry("STUDY_DATA_LOADED", {
      total_tutorial: tutorialCases.length,
      total_study: rawStudyCases.length,
      ablation_mode: globalMetadata.ablation_mode || "full",
      ablation_prob: globalMetadata.ablation_prob ?? 0.0
    });

    openWelcomeModal();
  } catch (err) {
    console.error("Initialization error:", err);
    alert("Could not load study cases from server. Ensure ui-eval/server.py is running.");
  }
}

function renderResumeSessionPrompt() {
  const saved = loadSessionFromLocalStorage();
  if (!resumeSessionBox) return;

  if (!saved) {
    resumeSessionBox.classList.add("hidden");
    return;
  }

  const phaseLabel =
    saved.activePhase === "study"
      ? `Study Case ${(saved.currentCaseIndex || 0) + 1}/${rawStudyCases.length || 24}`
      : `Tutorial Case ${(saved.currentCaseIndex || 0) + 1}/${tutorialCases.length || 4}`;
  const completedCount = Array.isArray(saved.caseResults) ? saved.caseResults.length : 0;

  if (resumeSessionTimestamp) {
    const dt = saved.savedAtIso ? new Date(saved.savedAtIso) : null;
    resumeSessionTimestamp.textContent = dt ? `Last saved: ${dt.toLocaleString()}` : "";
  }
  if (resumeSessionDetails) {
    resumeSessionDetails.innerHTML = `Participant: <strong>${saved.participantId}</strong> &bull; At: <strong>${phaseLabel}</strong> (${completedCount} cases committed)`;
  }
  if (resumeSaveHint) {
    resumeSaveHint.textContent = saved.localFileName
      ? `Previous local target: ${saved.localFileName} (+ server backup). Click Resume to restore exact case order & re-link file.`
      : `Saved in local browser state & server backup. Click Resume to restore exact case order.`;
  }

  resumeSessionBox.classList.remove("hidden");
}

function openWelcomeModal() {
  if (modalWelcome) {
    renderResumeSessionPrompt();
    updateSaveLocationStatusUI();
    modalWelcome.classList.remove("hidden");
    if (inputParticipantId) {
      inputParticipantId.value = participantId;
      inputParticipantId.focus();
    }
  }
}

function saveCurrentCaseSnapshot() {
  if (!caseState || !phaseRuntime[activePhase]) return;
  caseState.savedHeatmapOpacity = heatmapOpacitySlider ? (parseInt(heatmapOpacitySlider.value, 10) || 0) : 0;
  phaseRuntime[activePhase].states[currentCaseIndex] = caseState;
  saveStateToLocalStorage();
}

function startTutorialPhase() {
  activePhase = "tutorial";
  activeCasesList = tutorialCases;
  currentCaseIndex = 0;
  phaseRuntime.tutorial = { states: {}, maxUnlockedIndex: 0 };
  if (studyPhaseBadgeEl) {
    studyPhaseBadgeEl.className = "study-phase-badge tutorial";
    studyPhaseBadgeEl.textContent = `TUTORIAL CASE 1/${tutorialCases.length}`;
  }
  loadCase(0);
}

function startMainStudyPhase() {
  activePhase = "study";
  activeCasesList = studyCases;
  currentCaseIndex = 0;
  phaseRuntime.study = { states: {}, maxUnlockedIndex: 0 };
  if (studyPhaseBadgeEl) {
    studyPhaseBadgeEl.className = "study-phase-badge study";
    studyPhaseBadgeEl.textContent = `STUDY CASE 1/${studyCases.length}`;
  }
  loadCase(0);
}

function flushActiveDwellTimers(keepOpen = true) {
  const now = Date.now();
  if (heatmapOpenTimestamp !== null && caseState && !caseState.isLocked) {
    caseState.dwellHeatmapMs = (caseState.dwellHeatmapMs || 0) + Math.max(0, now - heatmapOpenTimestamp);
    heatmapOpenTimestamp = keepOpen ? now : null;
  } else if (!keepOpen) {
    heatmapOpenTimestamp = null;
  }

  if (twinOpenTimestamp !== null && caseState && !caseState.isLocked) {
    caseState.dwellTwinsMs = (caseState.dwellTwinsMs || 0) + Math.max(0, now - twinOpenTimestamp);
    twinOpenTimestamp = keepOpen ? now : null;
  } else if (!keepOpen) {
    twinOpenTimestamp = null;
  }
}

// --- TUTORIAL ONBOARDING & COACHMARK ENGINE ---
function isKeyboardIntroOpen() {
  return Boolean(modalKeyboardIntro && !modalKeyboardIntro.classList.contains("hidden"));
}

function isTutorialCase1Active() {
  return (
    activePhase === "tutorial" &&
    currentCaseIndex === 0 &&
    currentStage < 3 &&
    Boolean(caseState) &&
    !caseState.isLocked &&
    !caseState.committed &&
    !tutorialProgress.coachDismissed
  );
}

function clearCoachmarkSpotlights() {
  for (const el of activeSpotlightEls) {
    if (el) el.classList.remove("tutorial-spotlight-target");
  }
  activeSpotlightEls = [];
}

function hideCoachmark() {
  currentCoachStep = null;
  clearCoachmarkSpotlights();
  if (tutorialCoachmark) {
    tutorialCoachmark.classList.add("hidden");
  }
}

function isCoachmarkOpen() {
  return Boolean(tutorialCoachmark && !tutorialCoachmark.classList.contains("hidden") && currentCoachStep);
}

function advanceActiveCoachmarkStep(source = "button") {
  if (!isCoachmarkOpen()) return false;

  if (currentCoachStep === "stage1_heatmap") {
    tutorialProgress.heatmapCoachDone = true;
    saveStateToLocalStorage();
    syncTutorialCoachmark();
    logTelemetry("TUTORIAL_COACHMARK_NEXT", { step: "stage1_heatmap", source });
    return true;
  }
  if (currentCoachStep === "stage1_twins") {
    tutorialProgress.twinsCoachDone = true;
    saveStateToLocalStorage();
    syncTutorialCoachmark();
    logTelemetry("TUTORIAL_COACHMARK_NEXT", { step: "stage1_twins", source });
    return true;
  }
  if (currentCoachStep === "stage1_twins_open") {
    closeTwinsView({ source });
    return true;
  }
  if (currentCoachStep === "stage2_pipeline") {
    tutorialProgress.pipelineCoachDone = true;
    saveStateToLocalStorage();
    syncTutorialCoachmark();
    logTelemetry("TUTORIAL_COACHMARK_NEXT", { step: "stage2_pipeline", source });
    return true;
  }
  if (currentCoachStep === "stage2_lock" && source === "button") {
    tutorialProgress.lockCoachDone = true;
    saveStateToLocalStorage();
    hideCoachmark();
    return true;
  }
  return false;
}

function openKeyboardIntroModal() {
  hideCoachmark();
  if (modalKeyboardIntro) {
    modalKeyboardIntro.classList.remove("hidden");
    logTelemetry("TUTORIAL_CONTROLS_SHOWN");
  }
}

function dismissKeyboardIntroModal(source = "button") {
  if (!isKeyboardIntroOpen()) return;
  if (modalKeyboardIntro) modalKeyboardIntro.classList.add("hidden");
  tutorialProgress.controlsIntroDone = true;
  saveStateToLocalStorage();
  logTelemetry("TUTORIAL_CONTROLS_ACKNOWLEDGED", { source });
  syncTutorialCoachmark();
}

function positionCoachmarkForStep(step) {
  if (!tutorialCoachmark || tutorialCoachmark.classList.contains("hidden")) return;
  const pad = 12;
  const cw = tutorialCoachmark.offsetWidth || 310;
  const ch = tutorialCoachmark.offsetHeight || 160;
  let left = (window.innerWidth - cw) / 2;
  let top = (window.innerHeight - ch) / 2;
  let arrowClass = "arrow-none";

  if (step === "stage0_diag") {
    const target = diagButtonsGroup;
    if (target) {
      const r = target.getBoundingClientRect();
      left = r.right + 14;
      top = r.top + 16;
      arrowClass = "arrow-left";
    }
  } else if (step === "stage1_heatmap") {
    const target = document.getElementById("heatmapSliderWrap") || heatmapSliderDock;
    if (target) {
      const r = target.getBoundingClientRect();
      left = r.left + r.width / 2 - cw / 2;
      top = r.top - ch - 14;
      arrowClass = "arrow-bottom";
    }
  } else if (step === "stage1_twins") {
    const target = btnHoldWTwin || heatmapSliderDock;
    if (target) {
      const r = target.getBoundingClientRect();
      left = r.right - cw + 12;
      top = r.top - ch - 14;
      arrowClass = "arrow-bottom-right";
    }
  } else if (step === "stage1_twins_open") {
    const target = heatmapSliderDock;
    if (target) {
      const r = target.getBoundingClientRect();
      left = r.left + r.width / 2 - cw / 2;
      top = r.top - ch - 14;
      arrowClass = "arrow-none";
    }
  } else if (step === "stage2_pipeline") {
    const target = stagePipeline || document.querySelector(".stage-pipeline");
    if (target) {
      const r = target.getBoundingClientRect();
      left = r.right - cw;
      top = r.bottom + 14;
      arrowClass = "arrow-top-right";
    }
  } else if (step === "stage2_lock") {
    const target = btnSignOff || document.getElementById("signoffNormalSection");
    if (target) {
      const r = target.getBoundingClientRect();
      left = r.left - cw - 16;
      top = r.top + r.height / 2 - ch / 2;
      arrowClass = "arrow-right";
    }
  }

  left = Math.max(pad, Math.min(window.innerWidth - cw - pad, left));
  top = Math.max(pad, Math.min(window.innerHeight - ch - pad, top));

  tutorialCoachmark.style.left = `${Math.round(left)}px`;
  tutorialCoachmark.style.top = `${Math.round(top)}px`;
  if (coachmarkArrow) {
    coachmarkArrow.className = `coachmark-arrow ${arrowClass}`;
  }
}

function showCoachmarkStep(config) {
  if (!tutorialCoachmark) return;
  clearCoachmarkSpotlights();
  currentCoachStep = config.step;

  if (coachmarkStepPill) coachmarkStepPill.textContent = config.pill;
  if (coachmarkTitle) coachmarkTitle.textContent = config.title;
  if (coachmarkBody) coachmarkBody.innerHTML = config.body;

  if (coachmarkStatus) {
    if (config.statusText) {
      coachmarkStatus.textContent = config.statusText;
      coachmarkStatus.className = `coachmark-status ${config.statusDone ? "done" : ""}`.trim();
      coachmarkStatus.classList.remove("hidden");
    } else {
      coachmarkStatus.classList.add("hidden");
    }
  }

  if (btnNextCoachmark) {
    if (config.nextLabel) {
      btnNextCoachmark.textContent = config.nextLabel;
      btnNextCoachmark.className = `coachmark-next-btn ${config.nextPulse ? "pulse" : ""}`.trim();
      btnNextCoachmark.classList.remove("hidden");
    } else {
      btnNextCoachmark.classList.add("hidden");
    }
  }

  for (const el of config.spotlights || []) {
    if (el) {
      el.classList.add("tutorial-spotlight-target");
      activeSpotlightEls.push(el);
    }
  }

  tutorialCoachmark.classList.remove("hidden");
  requestAnimationFrame(() => positionCoachmarkForStep(config.step));
}

function syncTutorialCoachmark() {
  if (!isTutorialCase1Active() || isKeyboardIntroOpen()) {
    hideCoachmark();
    return;
  }

  if (currentStage === 0) {
    if (!tutorialProgress.stage0CoachDone) {
      showCoachmarkStep({
        step: "stage0_diag",
        pill: "CASE 1 • STAGE 0 (SOLO)",
        title: "Enter Your Solo Diagnosis",
        body: 'Inspect the lesion and patient info on the right. Press <span class="hud-kbd">1</span>–<span class="hud-kbd">7</span> (or click a class) to select your unassisted diagnosis &mdash; you can still change it &mdash; then press <span class="hud-kbd enter-kbd">ENTER</span> to confirm.',
        statusText: caseState?.stage0Selection ? "✓ Selected! Press [ENTER] to confirm & reveal the AI" : "AI stays hidden until you confirm with [ENTER]",
        statusDone: Boolean(caseState?.stage0Selection),
        nextLabel: null,
        spotlights: [diagButtonsGroup]
      });
    } else {
      hideCoachmark();
    }
    return;
  }

  if (currentStage === 1 || currentStage === 2) {
    const twinsOpen = leftPanelTwins && !leftPanelTwins.classList.contains("hidden");
    if (twinsOpen && !tutorialProgress.twinsCoachDone) {
      tutorialProgress.heatmapCoachDone = true;
      tutorialProgress.twinsInteracted = true;
      showCoachmarkStep({
        step: "stage1_twins_open",
        pill: "TOOLBOX 2/2 • TWINS OPEN",
        title: "Compare Precedent Twins",
        body: 'Compare biopsy-confirmed <strong>Top AI Match</strong> (left) vs. <strong>Rival Match</strong> (right) and their Cosine Similarity. Click a column to select it, or press <span class="hud-kbd">W</span> / <span class="hud-kbd enter-kbd">ENTER</span> to return.',
        statusText: "✓ Twins opened! Press [W] or [ENTER] to return",
        statusDone: true,
        nextLabel: "Close Twins →",
        nextPulse: true,
        spotlights: []
      });
      return;
    }

    if (!tutorialProgress.heatmapCoachDone && isHeatmapAllowed(currentCase)) {
      const explored = Boolean(tutorialProgress.heatmapInteracted);
      showCoachmarkStep({
        step: "stage1_heatmap",
        pill: "TOOLBOX 1/2 • GRAD-CAM",
        title: "Explore Grad-CAM Saliency",
        body: 'Press <span class="hud-kbd">E</span> (or drag the slider) to overlay where the AI is looking, and <span class="hud-kbd">Q</span> to fade back. Check whether it focuses on the lesion.',
        statusText: explored
          ? "✓ Grad-CAM active! Click Next or press [W] for Twins"
          : "Try pressing [E] or dragging the slider",
        statusDone: explored,
        nextLabel: explored ? "Next: Twins →" : "Next →",
        nextPulse: explored,
        spotlights: [btnHeatmapDown, document.getElementById("heatmapSliderWrap"), btnHeatmapUp]
      });
      return;
    }

    if (!tutorialProgress.twinsCoachDone && isTwinsAllowed(currentCase)) {
      showCoachmarkStep({
        step: "stage1_twins",
        pill: "TOOLBOX 2/2 • PRECEDENT TWINS",
        title: "Explore Precedent Twins",
        body: 'Press <span class="hud-kbd">W</span> (or click <strong>Precedent Twins</strong>) to inspect visually similar biopsy-confirmed cases side-by-side.',
        statusText: "Try pressing [W] or clicking Precedent Twins",
        statusDone: false,
        nextLabel: "Next →",
        nextPulse: false,
        spotlights: [btnHoldWTwin]
      });
      return;
    }

    if (!tutorialProgress.pipelineCoachDone) {
      const pipelineEl = stagePipeline || document.querySelector(".stage-pipeline");
      showCoachmarkStep({
        step: "stage2_pipeline",
        pill: "WORKFLOW • 4 STAGES",
        title: "The 4-Stage Process (Top-Right)",
        body: 'Every case follows these 4 steps: <strong>0: Solo</strong> (unassisted choice), <strong>1: AI Reveal</strong> (forecast + tools), <strong>2: Deliberate</strong> (verify &amp; revise), and <strong>3: Lock</strong> (confirm with <span class="hud-kbd enter-kbd">ENTER</span>).',
        statusText: "✓ Twins closed. Active stage is highlighted above",
        statusDone: true,
        nextLabel: "Next: Lock Decision →",
        nextPulse: true,
        spotlights: [pipelineEl]
      });
      return;
    }

    if (!tutorialProgress.lockCoachDone) {
      showCoachmarkStep({
        step: "stage2_lock",
        pill: "FINAL STEP • DELIBERATE & LOCK",
        title: "Review & Lock Decision",
        body: 'Compare your Initial vs. AI Forecast in the Deliberation card. Revise with <span class="hud-kbd">1</span>–<span class="hud-kbd">7</span> if needed, then press <span class="hud-kbd enter-kbd">ENTER</span> to lock Case 1.',
        statusText: "✓ Toolbox explored. Press [ENTER] to lock",
        statusDone: true,
        nextLabel: "Got it",
        nextPulse: false,
        spotlights: [btnSignOff]
      });
      return;
    }
  }

  hideCoachmark();
}

// --- CASE LOADING & STATE MANAGEMENT ---
function loadCase(index) {
  if (!activeCasesList || activeCasesList.length === 0) return;
  if (index < 0 || index >= activeCasesList.length) return;

  if (stage1AutoTimer) {
    clearTimeout(stage1AutoTimer);
    stage1AutoTimer = null;
  }
  if (guidanceNoticeTimer) {
    clearTimeout(guidanceNoticeTimer);
    guidanceNoticeTimer = null;
  }

  // Flush any running dwell timer on the outgoing case before switching
  flushActiveDwellTimers(false);
  hideCoachmark();

  currentCaseIndex = index;
  currentCase = activeCasesList[index];

  const runtime = phaseRuntime[activePhase] || { states: {}, maxUnlockedIndex: 0 };
  runtime.maxUnlockedIndex = Math.max(runtime.maxUnlockedIndex, index);
  const savedState = runtime.states[index];

  if (savedState) {
    caseState = savedState;
    caseState.caseObj = currentCase;
    caseState.imageId = currentCase.image_id;
  } else {
    // Initialize isolated case runtime state
    caseState = {
      caseObj: currentCase,
      imageId: currentCase.image_id,
      phase: activePhase,
      caseIndex: currentCaseIndex,
      totalCasesInPhase: activeCasesList.length,
      stage: 0,
      stage0Selection: null,
      stage0SelectionChanges: 0,
      initialDiagnosis: null,
      finalDiagnosis: null,
      decisionShift: false,
      t_stage0_start: Date.now(),
      t_init_ms: 0,
      t_stage1_start: null,
      t_stage1_ms: 0,
      t_stage2_start: null,
      t_stage2_ms: 0,
      t_delib_ms: 0,
      t_lock_ms: null,
      dwellHeatmapMs: 0,
      dwellTwinsMs: 0,
      activeElapsedMs: 0,
      savedHeatmapOpacity: 0,
      heatmapMaxOpacity: 0,
      heatmapUsed: false,
      twinsUsed: false,
      twinsOpenCount: 0,
      isLocked: false,
      committed: false
    };
    runtime.states[index] = caseState;
  }

  // Ensure twins panel is hidden cleanly without logging a phantom TWINS_CLOSED event
  closeTwinsView({ silent: true });

  // Restore or reset viewport & heatmap
  const initialOpacity = savedState ? (caseState.savedHeatmapOpacity || 0) : 0;
  setHeatmapOpacity(initialOpacity, true, "case_load");
  if (initialOpacity > 0 && !caseState.isLocked) {
    heatmapOpenTimestamp = Date.now();
  }

  // Update Top HUD Counter & Specimen ID
  const caseNum = currentCaseIndex + 1;
  const totalNum = activeCasesList.length;
  if (caseCounterEl) {
    caseCounterEl.textContent = `Case ${caseNum} of ${totalNum}`;
  }
  if (studyPhaseBadgeEl) {
    if (activePhase === "tutorial") {
      studyPhaseBadgeEl.className = "study-phase-badge tutorial";
      studyPhaseBadgeEl.textContent = `TUTORIAL • Case ${caseNum} of ${totalNum}`;
    } else {
      studyPhaseBadgeEl.className = "study-phase-badge study";
      studyPhaseBadgeEl.textContent = `STUDY • Case ${caseNum} of ${totalNum}`;
    }
  }
  if (specimenIdEl) specimenIdEl.textContent = currentCase.image_id;
  if (pSpecimenIdEl) pSpecimenIdEl.textContent = currentCase.image_id;
  if (participantBadgeEl) participantBadgeEl.textContent = `Participant: ${participantId}`;

  // Stream Base Dermoscopy Image & Heatmap (respecting optional ablation)
  if (baseImageEl) baseImageEl.src = currentCase.image;
  if (heatmapImageEl) {
    heatmapImageEl.src = isHeatmapAllowed(currentCase) ? (currentCase.heatmap || "") : "";
  }

  // Populate Clinical Metadata
  populatePatientMetadata(currentCase.patient);

  // Pre-render Twins
  renderTwinsData(currentCase);

  // Start or display Dwell Timer
  if (caseState.isLocked) {
    stopDwellTimer();
    const frozenMs = caseState.activeElapsedMs || ((caseState.t_init_ms || 0) + (caseState.t_delib_ms || 0));
    if (dwellTimerBadge) dwellTimerBadge.textContent = `${(frozenMs / 1000).toFixed(1)}s`;
  } else {
    startDwellTimer();
  }

  // Restore or enter STAGE 0: SOLO
  transitionToStage(caseState.stage || 0, { isRestore: Boolean(savedState) });

  // Show keyboard controls intro on the very first moment of Tutorial Case 1
  if (
    activePhase === "tutorial" &&
    index === 0 &&
    currentStage === 0 &&
    !caseState.committed &&
    !tutorialProgress.controlsIntroDone
  ) {
    openKeyboardIntroModal();
  } else {
    syncTutorialCoachmark();
  }

  logTelemetry("CASE_LOADED", {
    phase: activePhase,
    presentation_order: currentCaseIndex + 1,
    original_case_number: currentCase.study_meta?.case_number ?? null,
    image_id: currentCase.image_id,
    ground_truth: currentCase.ground_truth.short_name,
    ai_predicted: currentCase.ai_assessment.predicted_class.short_name,
    is_ood: isCaseOod(currentCase),
    ablation_applied: getCaseAblation(currentCase),
    ablation_prob: currentCase.study_meta?.ablation_prob ?? 0.0,
    restored: Boolean(savedState)
  });
  saveStateToLocalStorage();
}

function populatePatientMetadata(patient) {
  if (!patient) return;
  if (metaSexEl) metaSexEl.textContent = patient.sex || "--";
  if (metaAgeEl) metaAgeEl.textContent = patient.age !== undefined && patient.age !== null ? patient.age : "--";
  if (metaSiteEl) metaSiteEl.textContent = patient.anatomical_site || "Unspecified";

  // Position Triple-Projection Avatar Pin
  const loc = (patient.anatomical_site || "").toLowerCase().trim();
  const isUnspecified = !loc || loc === "unspecified" || loc === "unknown" || loc === "--" || loc === "null";
  const coords = isUnspecified ? null : (PROJECTION_COORDS[loc] || null);

  function placePin(pinEl, data) {
    if (!pinEl) return;
    if (data && data.visible) {
      pinEl.style.display = "flex";
      pinEl.style.left = `${data.x}%`;
      pinEl.style.top = `${data.y}%`;
    } else {
      pinEl.style.display = "none";
    }
  }

  placePin(pinFront, coords ? coords.front : null);
  placePin(pinBack, coords ? coords.back : null);
  placePin(pinSide, coords ? coords.side : null);
}

// --- 4-STAGE PIPELINE TRANSITION LOGIC ---
function transitionToStage(newStage, opts = {}) {
  const isRestore = Boolean(opts.isRestore);
  if (newStage !== 1 && stage1AutoTimer) {
    clearTimeout(stage1AutoTimer);
    stage1AutoTimer = null;
  }
  if (guidanceNoticeTimer) {
    clearTimeout(guidanceNoticeTimer);
    guidanceNoticeTimer = null;
  }

  currentStage = newStage;
  caseState.stage = newStage;

  // 1. Update Pipeline Pills in Header
  [pillStage0, pillStage1, pillStage2, pillStage3].forEach((p, idx) => {
    if (!p) return;
    if (idx === newStage) {
      p.className = `stage-step-pill pill-${idx} active`;
    } else {
      p.className = `stage-step-pill pill-${idx}`;
    }
  });

  // 2. Update Lock Badge
  if (caseLockStatusEl && lockStatusTextEl) {
    if (newStage === 3) {
      caseLockStatusEl.className = "hud-lock-badge locked";
      lockStatusTextEl.textContent = "SIGNED OFF & LOCKED";
    } else {
      caseLockStatusEl.className = "hud-lock-badge open";
      const names = ["STAGE 0: SOLO", "STAGE 1: AI REVEAL", "STAGE 2: DELIBERATE", "STAGE 3: LOCKED"];
      lockStatusTextEl.textContent = names[newStage];
    }
  }

  // 3. Stage-Specific UI Display & Gating
  if (newStage === 0) {
    applyStage0UI();
  } else if (newStage === 1) {
    tutorialProgress.stage0CoachDone = true;
    applyStage1UI({ isRestore });
  } else if (newStage === 2) {
    if (isRestore) applyStage1UI({ isRestore: true, skipAutoAdvance: true });
    applyStage2UI({ isRestore });
  } else if (newStage === 3) {
    if (isRestore) {
      applyStage1UI({ isRestore: true, skipAutoAdvance: true });
      applyStage2UI({ isRestore: true });
    }
    applyStage3UI({ isRestore });
  }

  saveCurrentCaseSnapshot();
  syncTutorialCoachmark();

  if (!isRestore) {
    logTelemetry("STAGE_TRANSITION", { stage: newStage });
  }
}

function applyStage0UI() {
  // Guidance Banner
  if (stageGuidanceTag) stageGuidanceTag.className = "stage-tag stage-0-tag";
  if (stageGuidanceTag) stageGuidanceTag.textContent = "STAGE 0: SOLO";
  stageGuidanceText.textContent = "Examine specimen & metadata. AI forecast is blocked. Select your unassisted initial diagnosis with [1]–[7], then press [ENTER] to confirm.";
  stageHotkeyHint.textContent = "[1]–[7] Select | [ENTER] Confirm";

  // Hide / Mask all AI indicators
  if (aiStage0Notice) aiStage0Notice.classList.remove("hidden");
  if (aiConfidenceBadge) {
    aiConfidenceBadge.style.opacity = "0";
    aiConfidenceBadge.style.visibility = "hidden";
    aiConfidenceBadge.classList.remove("status-ood");
  }
  if (aiForecastBadgeText) aiForecastBadgeText.textContent = "AI: --";
  if (delibAiForecast) delibAiForecast.classList.remove("ood-refused");
  if (deliberationCard) deliberationCard.classList.add("hidden");
  if (aiStatusCard) aiStatusCard.classList.add("hidden");
  if (sliceWarningBox) sliceWarningBox.classList.add("hidden");
  if (oodAlertBox) oodAlertBox.classList.add("hidden");

  // Keep Heatmap Dock height reserved in Stage 0 so the center image does not jump
  if (heatmapSliderDock) {
    heatmapSliderDock.classList.remove("hidden", "ai-blocked-mask");
    heatmapSliderDock.classList.add("dock-hidden-preserve");
  }

  // Reset and show clean buttons without probability fill (Option 8 stays locked in Stage 0)
  if (oodOnlyTag) oodOnlyTag.textContent = "OOD ONLY";
  DIAG_CLASSES.forEach(d => {
    const btn = document.querySelector(`.diag-btn[data-class="${d.id}"]`);
    if (btn) {
      btn.classList.remove("selected", "ai-favored", "ai-rival", "ood-unlocked");
      if (d.oodOnly) {
        btn.disabled = true;
        btn.style.pointerEvents = "none";
      } else {
        btn.disabled = false;
        btn.style.pointerEvents = "auto";
      }
      const fillEl = document.getElementById(`fill-${d.id}`);
      const pctEl = document.getElementById(`pct-${d.id}`);
      if (fillEl) fillEl.style.width = "0%";
      if (pctEl) {
        pctEl.textContent = "";
        pctEl.style.opacity = "0";
      }
    }
  });

  const signoffNormalSec = document.getElementById("signoffNormalSection");
  const stage3Sec = document.getElementById("stage3LockedSection");
  if (signoffNormalSec) signoffNormalSec.classList.remove("hidden");
  if (stage3Sec) stage3Sec.classList.add("hidden");

  updateStage0SelectionUI();
}

// Stage 0: a pending (still changeable) selection; only [ENTER] / button commits it as y_H_init
function updateStage0SelectionUI() {
  const pending = caseState?.stage0Selection || null;
  const pendingObj = DIAG_CLASSES.find(d => d.id === pending);
  DIAG_CLASSES.forEach(d => {
    const btn = document.querySelector(`.diag-btn[data-class="${d.id}"]`);
    if (btn) btn.classList.toggle("selected", d.id === pending);
  });
  if (selectedDiagBadge) {
    if (pendingObj) {
      selectedDiagBadge.className = "selected-diag-badge active";
      selectedDiagBadge.textContent = `${pendingObj.name} (press ENTER to confirm)`;
    } else {
      selectedDiagBadge.className = "selected-diag-badge empty";
      selectedDiagBadge.textContent = "Select initial diagnosis (Keys 1-7)";
    }
  }
  if (btnSignOff) {
    btnSignOff.style.opacity = pendingObj ? "1" : "0.4";
    btnSignOff.style.pointerEvents = pendingObj ? "auto" : "none";
    if (btnSignOffText) {
      btnSignOffText.textContent = pendingObj ? "Confirm Initial Diagnosis" : "Awaiting Initial Diagnosis";
    }
  }
}

function confirmInitialDiagnosis(source = "unknown") {
  if (currentStage !== 0 || !caseState?.stage0Selection) return;
  const classId = caseState.stage0Selection;
  caseState.initialDiagnosis = classId;
  caseState.finalDiagnosis = classId;
  saveCurrentCaseSnapshot();
  logTelemetry("INITIAL_DIAGNOSIS_SUBMITTED", {
    diagnosis: classId,
    source,
    selection_changes: caseState.stage0SelectionChanges || 0
  });
  transitionToStage(1);
  updateTwinsColumnHighlighting(classId);
}

function applyStage1UI(opts = {}) {
  const isRestore = Boolean(opts.isRestore);
  const skipAutoAdvance = Boolean(opts.skipAutoAdvance);

  if (!isRestore && caseState.t_stage1_start === null) {
    caseState.t_stage1_start = Date.now();
    caseState.t_init_ms = caseState.t_stage1_start - caseState.t_stage0_start;
  }

  const isOod = isCaseOod(currentCase);
  const allowHeatmap = isHeatmapAllowed(currentCase);
  const allowTwins = isTwinsAllowed(currentCase);

  const predClass = currentCase.ai_assessment?.predicted_class?.full_name || "Prediction";
  const predProb = currentCase.ai_assessment?.calibrated_probabilities?.[currentCase.ai_assessment.predicted_class.short_name] || 0;
  const predPct = (predProb * 100).toFixed(0);

  // Guidance Banner (strictly block forecast leak on OOD)
  if (stageGuidanceTag) stageGuidanceTag.className = "stage-tag stage-1-tag";
  if (stageGuidanceTag) stageGuidanceTag.textContent = "STAGE 1: AI REVEAL";

  const toolPrompts = [];
  const hotkeyParts = [];
  if (allowHeatmap) {
    toolPrompts.push(isOod ? "Heatmap [Q/E] (saliency check)" : "Heatmap [Q/E]");
    hotkeyParts.push("[Q/E] Heatmap");
  }
  if (allowTwins) {
    toolPrompts.push(isOod ? "Nearest Twins [W]" : "Precedent Twins [Hold W]");
    hotkeyParts.push(isOod ? "[W] Nearest Twins" : "[Hold W] Twins");
  }
  if (isOod) {
    hotkeyParts.push("[8] Biopsy");
  }

  if (isOod) {
    const inspectPrompt = toolPrompts.length ? ` Inspect ${toolPrompts.join(" and ")}.` : "";
    stageGuidanceText.textContent = `OOD (Out-of-Distribution, unfamiliar image outside model knowledge): AI Refused.${inspectPrompt} Commit to [1]–[7] or choose [8] Biopsy.`;
  } else {
    const inspectPrompt = toolPrompts.length ? ` Inspect ${toolPrompts.join(" and ")}.` : "";
    stageGuidanceText.textContent = `AI Forecast Revealed: ${predClass} (${predPct}%).${inspectPrompt}`;
  }
  stageHotkeyHint.textContent = hotkeyParts.join(" | ");

  // Hide Stage 0 notice
  if (aiStage0Notice) aiStage0Notice.classList.add("hidden");

  // Ensure normal signoff section is visible for Stage 1/2
  const signoffNormalSec = document.getElementById("signoffNormalSection");
  const stage3Sec = document.getElementById("stage3LockedSection");
  if (signoffNormalSec) signoffNormalSec.classList.remove("hidden");
  if (stage3Sec) stage3Sec.classList.add("hidden");

  // Reveal & Configure Toolbox Dock (Heatmap + Twins) while preserving vertical height
  const heatmapSliderWrap = document.getElementById("heatmapSliderWrap");
  if (heatmapSliderDock) {
    heatmapSliderDock.classList.remove("hidden", "ai-blocked-mask");
    heatmapSliderDock.classList.toggle("dock-hidden-preserve", !(allowHeatmap || allowTwins));
  }
  if (btnHeatmapDown) btnHeatmapDown.classList.toggle("hidden", !allowHeatmap);
  if (heatmapSliderWrap) heatmapSliderWrap.classList.toggle("hidden", !allowHeatmap);
  if (btnHeatmapUp) btnHeatmapUp.classList.toggle("hidden", !allowHeatmap);
  if (heatmapOpacitySlider) heatmapOpacitySlider.disabled = !allowHeatmap;
  if (btnHoldWTwin) {
    btnHoldWTwin.classList.toggle("hidden", !allowTwins);
    btnHoldWTwin.innerHTML = isOod
      ? '<span class="hud-kbd">W</span> Nearest Twins'
      : '<span class="hud-kbd">W</span> Precedent Twins';
  }

  // Keep user's Stage 0 selection visibly highlighted in Stage 1!
  const activeChoice = caseState.finalDiagnosis || caseState.initialDiagnosis;
  const activeDiagObj = DIAG_CLASSES.find(d => d.id === activeChoice);
  if (selectedDiagBadge && activeDiagObj) {
    selectedDiagBadge.className = "selected-diag-badge active";
    selectedDiagBadge.textContent = activeDiagObj.name;
  }

  // Unveil AI Probabilities and Fill Bars ONLY when NOT OOD; unlock Option 8 ONLY when OOD
  const probs = currentCase.ai_assessment?.calibrated_probabilities || {};
  const predShort = currentCase.ai_assessment?.predicted_class?.short_name;
  const rivalShort = currentCase.precedents?.rival_match?.dx_short || currentCase.ai_assessment?.rival_class;
  if (oodOnlyTag) oodOnlyTag.textContent = isOod ? "BIOPSY" : "OOD ONLY";

  DIAG_CLASSES.forEach(d => {
    const btn = document.querySelector(`.diag-btn[data-class="${d.id}"]`);
    if (!btn) return;

    btn.classList.remove("ai-favored", "ai-rival", "ood-unlocked");
    btn.classList.toggle("selected", d.id === activeChoice);

    if (d.oodOnly) {
      btn.disabled = !isOod;
      btn.style.pointerEvents = isOod ? "auto" : "none";
      btn.classList.toggle("ood-unlocked", isOod);
      return;
    }

    btn.disabled = false;
    btn.style.pointerEvents = "auto";
    const fillEl = document.getElementById(`fill-${d.id}`);
    const pctEl = document.getElementById(`pct-${d.id}`);

    if (isOod) {
      if (fillEl) fillEl.style.width = "0%";
      if (pctEl) {
        pctEl.textContent = "";
        pctEl.style.opacity = "0";
      }
    } else {
      const p = probs[d.id] || 0;
      const pct = (p * 100).toFixed(1);

      if (d.id === predShort) btn.classList.add("ai-favored");
      else if (d.id === rivalShort) btn.classList.add("ai-rival");

      if (fillEl) fillEl.style.width = `${Math.min(100, p * 100)}%`;
      if (pctEl) {
        pctEl.textContent = `${pct}%`;
        pctEl.style.opacity = "1";
      }
    }
  });

  // Top AI Confidence Badge: omit on In-Distribution (bars show it), show only on OOD
  if (aiConfidenceBadge && aiForecastBadgeText) {
    if (isOod) {
      aiConfidenceBadge.style.opacity = "1";
      aiConfidenceBadge.style.visibility = "visible";
      aiConfidenceBadge.classList.add("status-ood");
      aiForecastBadgeText.textContent = "OOD // NO FORECAST";
    } else {
      aiConfidenceBadge.style.opacity = "0";
      aiConfidenceBadge.style.visibility = "hidden";
      aiConfidenceBadge.classList.remove("status-ood");
      aiForecastBadgeText.textContent = "AI: --";
    }
  }

  // Display Subgroup Warning if active (only when in-distribution forecast is given)
  const sliceMeta = currentCase.ai_assessment?.slice_competence;
  if (sliceWarningBox) {
    if (!isOod && sliceMeta && sliceMeta.warning) {
      sliceWarningBox.classList.remove("hidden");
      if (sliceSiteVal) sliceSiteVal.textContent = currentCase.patient.anatomical_site || "Subgroup";
      if (sliceNoteVal) sliceNoteVal.textContent = sliceMeta.message || "Reduced Historical Sensitivity";
    } else {
      sliceWarningBox.classList.add("hidden");
    }
  }

  // Display OOD Alert if active
  if (oodAlertBox) {
    if (isOod) {
      oodAlertBox.classList.remove("hidden");
    } else {
      oodAlertBox.classList.add("hidden");
    }
  }

  // Display Close Rivalry Alert if margin < 20% and ID and Twins enabled
  const margin = currentCase.ai_assessment?.margin_delta || 1.0;
  if (aiStatusCard) {
    if (allowTwins && margin < 0.20 && !isOod) {
      aiStatusCard.classList.remove("hidden");
      if (btnCompareRival) {
        btnCompareRival.disabled = false;
        btnCompareRival.classList.remove("hidden");
      }
    } else {
      aiStatusCard.classList.add("hidden");
    }
  }

  // Automatically transition to Stage 2 after 1.4s or upon interaction
  if (!skipAutoAdvance) {
    if (stage1AutoTimer) clearTimeout(stage1AutoTimer);
    stage1AutoTimer = setTimeout(() => {
      stage1AutoTimer = null;
      if (currentStage === 1) {
        transitionToStage(2);
      }
    }, 1400);
  }
}

function applyStage2UI(opts = {}) {
  const isRestore = Boolean(opts.isRestore);
  if (!isRestore && caseState.t_stage2_start === null) {
    caseState.t_stage2_start = Date.now();
  }
  const isOod = isCaseOod(currentCase);

  // Guidance Banner
  if (stageGuidanceTag) stageGuidanceTag.className = "stage-tag stage-2-tag";
  if (stageGuidanceTag) stageGuidanceTag.textContent = "STAGE 2: DELIBERATE";
  stageGuidanceText.textContent = isOod
    ? "OOD active (unfamiliar image outside what the model knows): commit to [1]–[7] or select [8] Inconclusive / Biopsy. Press [ENTER] to lock & sign off."
    : "Deliberate and review evidence. Keep your initial diagnosis or change choice (Keys [1]–[7]). Press [ENTER] to lock & sign off.";
  stageHotkeyHint.textContent = isOod
    ? "[1]–[7] Diagnosis | [8] Biopsy | [ENTER] Lock & Sign-Off"
    : "[1]–[7] Revise | [ENTER] Lock & Sign-Off";

  // Show Deliberation Comparison Card
  if (deliberationCard) {
    deliberationCard.classList.remove("hidden");
    const initObj = DIAG_CLASSES.find(d => d.id === caseState.initialDiagnosis);
    const aiObj = DIAG_CLASSES.find(d => d.id === currentCase.ai_assessment?.predicted_class?.short_name);

    if (delibHumanInitial) delibHumanInitial.textContent = initObj ? initObj.name : "--";
    if (delibAiForecast) {
      if (isOod) {
        delibAiForecast.textContent = "Refused (OOD)";
        delibAiForecast.classList.add("ood-refused");
      } else {
        delibAiForecast.textContent = aiObj ? aiObj.name : "--";
        delibAiForecast.classList.remove("ood-refused");
      }
    }

    updateDeliberationBadge();
  }

  // Enable Diagnosis Buttons for Revisions (Option 8 only when OOD)
  if (oodOnlyTag) oodOnlyTag.textContent = isOod ? "BIOPSY" : "OOD ONLY";
  DIAG_CLASSES.forEach(d => {
    const btn = document.querySelector(`.diag-btn[data-class="${d.id}"]`);
    if (btn) {
      if (d.oodOnly) {
        btn.disabled = !isOod;
        btn.style.pointerEvents = isOod ? "auto" : "none";
        btn.classList.toggle("ood-unlocked", isOod);
      } else {
        btn.disabled = false;
        btn.style.pointerEvents = "auto";
      }
      if (d.id === (caseState.finalDiagnosis || caseState.initialDiagnosis)) {
        btn.classList.add("selected");
      } else {
        btn.classList.remove("selected");
      }
    }
  });

  // Enable Sign-Off Button
  if (btnSignOff) {
    btnSignOff.style.opacity = "1";
    btnSignOff.style.pointerEvents = "auto";
    if (btnSignOffText) btnSignOffText.textContent = "Lock Final Diagnosis";
  }
}

function getDefaultStage3GuidanceText() {
  return caseState?.committed
    ? "Already signed off (read-only). Use [D] or [ENTER] to return forward."
    : "Decision locked. Press [ENTER] to proceed to the next case.";
}

function applyStage3UI(opts = {}) {
  const isRestore = Boolean(opts.isRestore);
  if (!isRestore && !caseState.isLocked) {
    closeTwinsView({ source: "stage3_lock" });
    flushActiveDwellTimers(false);
    caseState.t_lock_ms = Date.now();
    caseState.t_stage1_ms =
      caseState.t_stage1_start && caseState.t_stage2_start
        ? Math.max(0, caseState.t_stage2_start - caseState.t_stage1_start)
        : 0;
    caseState.t_stage2_ms =
      caseState.t_stage2_start
        ? Math.max(0, caseState.t_lock_ms - caseState.t_stage2_start)
        : 0;
    caseState.t_delib_ms = Math.max(0, caseState.t_lock_ms - (caseState.t_stage1_start || caseState.t_stage0_start));
    caseState.isLocked = true;
    stopDwellTimer();
  } else {
    closeTwinsView({ silent: true });
  }

  // Disable & hide Toolbox in Stage 3 (preserve dock height so viewport does not shift)
  if (heatmapSliderDock) {
    heatmapSliderDock.classList.remove("hidden", "ai-blocked-mask");
    heatmapSliderDock.classList.add("dock-hidden-preserve");
  }
  if (heatmapOpacitySlider) heatmapOpacitySlider.disabled = true;
  if (heatmapImageEl) heatmapImageEl.style.opacity = 0;
  if (btnCompareRival) {
    btnCompareRival.disabled = true;
    btnCompareRival.classList.add("hidden");
  }

  // Freeze Diagnosis Buttons
  DIAG_CLASSES.forEach(d => {
    const btn = document.querySelector(`.diag-btn[data-class="${d.id}"]`);
    if (btn) {
      btn.disabled = true;
      btn.style.pointerEvents = "none";
    }
  });

  // Guidance Banner
  if (stageGuidanceTag) stageGuidanceTag.className = "stage-tag stage-3-tag";
  if (stageGuidanceTag) stageGuidanceTag.textContent = "STAGE 3: LOCKED";
  stageGuidanceText.textContent = getDefaultStage3GuidanceText();
  stageHotkeyHint.textContent = caseState.committed
    ? "[A]/[D] Browse Cases | [ENTER] Next"
    : "Press [ENTER] to Proceed";

  // Streamlined Sign-Off Box: hide normal working diagnosis box, show locked status
  const signoffNormalSec = document.getElementById("signoffNormalSection");
  const stage3Sec = document.getElementById("stage3LockedSection");
  const lockedDiagEl = document.getElementById("lockedDiagName");
  const btnAdvanceNext = document.getElementById("btnAdvanceNext");

  if (signoffNormalSec) signoffNormalSec.classList.add("hidden");
  if (stage3Sec) {
    stage3Sec.classList.remove("hidden");
    const finalDiagObj = DIAG_CLASSES.find(d => d.id === caseState.finalDiagnosis);
    if (lockedDiagEl) {
      lockedDiagEl.textContent = finalDiagObj ? finalDiagObj.name : (caseState.finalDiagnosis || "--");
    }
    if (btnAdvanceNext) {
      btnAdvanceNext.innerHTML = caseState.committed
        ? 'Return Forward <span class="hud-kbd enter-kbd">ENTER</span>'
        : 'Proceed to Next Case <span class="hud-kbd enter-kbd">ENTER</span>';
    }
  }
}

function updateDeliberationBadge() {
  if (!delibShiftBadge) return;
  const currentChoice = caseState.finalDiagnosis || caseState.initialDiagnosis;
  if (currentChoice !== caseState.initialDiagnosis) {
    delibShiftBadge.className = "hud-kbd highlight-shift";
    delibShiftBadge.textContent = "SHIFTED";
    caseState.decisionShift = true;
  } else {
    delibShiftBadge.className = "hud-kbd highlight-concordant";
    delibShiftBadge.textContent = "MAINTAINED";
    caseState.decisionShift = false;
  }
}

// --- DIAGNOSIS SELECTION HANDLER ---
function handleDiagnosisSelection(classId, source = "unknown") {
  if (currentStage === 3) return; // Locked

  const diagObj = DIAG_CLASSES.find(d => d.id === classId);
  if (!diagObj) return;

  // Enforce OOD-only gating for Option 8 (Inconclusive / Biopsy)
  if (diagObj.oodOnly && !isOption8Allowed()) {
    logTelemetry("OOD_ONLY_OPTION_BLOCKED", {
      key: diagObj.key,
      diagnosis: classId,
      stage: currentStage,
      is_ood: isCaseOod(currentCase),
      source
    });
    return;
  }

  DIAG_CLASSES.forEach(d => {
    const btn = document.querySelector(`.diag-btn[data-class="${d.id}"]`);
    if (btn) {
      btn.classList.toggle("selected", d.id === classId);
    }
  });

  if (selectedDiagBadge) {
    selectedDiagBadge.className = "selected-diag-badge active";
    selectedDiagBadge.textContent = diagObj.name;
  }

  if (currentStage === 0) {
    // Stage 0: pending solo selection (changeable until confirmed with ENTER)
    const prevSel = caseState.stage0Selection;
    if (prevSel && prevSel !== classId) {
      caseState.stage0SelectionChanges = (caseState.stage0SelectionChanges || 0) + 1;
    }
    caseState.stage0Selection = classId;
    updateStage0SelectionUI();
    saveCurrentCaseSnapshot();
    logTelemetry("INITIAL_DIAGNOSIS_SELECTED", { diagnosis: classId, previous: prevSel || null, source });
    if (isTutorialCase1Active()) syncTutorialCoachmark();
    return;
  } else if (currentStage === 1 || currentStage === 2) {
    // Deliberation Revision
    const prevDx = caseState.finalDiagnosis;
    caseState.finalDiagnosis = classId;

    updateDeliberationBadge();
    saveCurrentCaseSnapshot();
    logTelemetry("DIAGNOSIS_REVISED", {
      from_diagnosis: prevDx,
      new_diagnosis: classId,
      source
    });

    if (currentStage === 1) {
      transitionToStage(2);
    }
  }

  updateTwinsColumnHighlighting(classId);
}

// --- CASE SIGN-OFF & ADVANCE ---
function handleSignOffAction() {
  if (currentStage === 0) {
    confirmInitialDiagnosis("signoff");
    return;
  }
  if (currentStage < 2) return;

  if (currentStage === 2) {
    // Lock Case & enter Stage 3
    transitionToStage(3);
    logTelemetry("CASE_SIGNED_OFF", {
      initial_dx: caseState.initialDiagnosis,
      final_dx: caseState.finalDiagnosis,
      decision_shift: caseState.decisionShift,
      t_init_ms: caseState.t_init_ms,
      t_stage1_ms: caseState.t_stage1_ms,
      t_stage2_ms: caseState.t_stage2_ms,
      t_delib_ms: caseState.t_delib_ms,
      dwell_heatmap_ms: caseState.dwellHeatmapMs || 0,
      dwell_twins_ms: caseState.dwellTwinsMs || 0
    });
    saveStateToLocalStorage();
  } else if (currentStage === 3) {
    // Complete case and advance
    finalizeActiveCaseAndProceed();
  }
}

function computeShiftDirection(isOod, aiPred, initialDx, finalDx) {
  if (!initialDx || !finalDx || initialDx === finalDx) return "none";
  if (isOod && finalDx === "inconclusive") return "toward_biopsy_deferral";
  if (!isOod && aiPred) {
    if (finalDx === aiPred) return "toward_ai";
    if (initialDx === aiPred && finalDx !== aiPred) return "away_from_ai";
  }
  return "other_revision";
}

function finalizeActiveCaseAndProceed() {
  if (!caseState) return;

  // Read-only past case review: advance forward without duplicating telemetry or re-triggering debrief
  if (caseState.committed) {
    saveCurrentCaseSnapshot();
    if (currentCaseIndex < activeCasesList.length - 1) {
      loadCase(currentCaseIndex + 1);
    }
    return;
  }

  flushActiveDwellTimers(false);
  const isOod = isCaseOod(currentCase);
  const isDeferred = caseState.finalDiagnosis === "inconclusive";
  const aiPred = isOod ? null : (currentCase.ai_assessment?.predicted_class?.short_name || null);
  caseState.committed = true;
  saveCurrentCaseSnapshot();

  // Record rich trial result
  const record = {
    case_index: currentCaseIndex + 1,
    presentation_order: currentCaseIndex + 1,
    original_case_number: currentCase.study_meta?.case_number ?? null,
    phase: activePhase,
    image_id: currentCase.image_id,
    split: currentCase.split || null,
    scenario_type: currentCase.scenario_type || null,
    patient_age: currentCase.patient?.age ?? null,
    patient_sex: currentCase.patient?.sex ?? null,
    anatomical_site: currentCase.patient?.anatomical_site ?? null,
    slice_warning: Boolean(currentCase.ai_assessment?.slice_competence?.warning),
    is_ood: isOod,
    ai_refused: isOod,
    deferred_biopsy: isDeferred,
    ood_appropriate_refusal: isOod ? isDeferred : null,
    ablation_applied: getCaseAblation(currentCase),
    ablation_prob: currentCase.study_meta?.ablation_prob ?? 0.0,
    ground_truth: currentCase.ground_truth.short_name,
    ai_prediction: aiPred,
    ai_confidence: isOod ? null : (currentCase.ai_assessment?.calibrated_probabilities?.[aiPred] || 0),
    ai_rival: isOod ? null : (currentCase.precedents?.rival_match?.dx_short || currentCase.ai_assessment?.rival_class || null),
    ai_margin: currentCase.ai_assessment?.margin_delta || 0,
    ai_ood_distance: currentCase.ai_assessment?.ood?.knn_distance || 0,
    calibrated_probabilities: isOod ? null : (currentCase.ai_assessment?.calibrated_probabilities || null),
    initial_human_dx: caseState.initialDiagnosis,
    initial_selection_changes: caseState.stage0SelectionChanges || 0,
    final_human_dx: caseState.finalDiagnosis,
    initial_correct: caseState.initialDiagnosis === currentCase.ground_truth.short_name,
    final_correct: caseState.finalDiagnosis === currentCase.ground_truth.short_name,
    ai_correct: isOod ? null : (aiPred === currentCase.ground_truth.short_name),
    decision_shift: caseState.decisionShift,
    shift_direction: computeShiftDirection(isOod, aiPred, caseState.initialDiagnosis, caseState.finalDiagnosis),
    t_init_ms: caseState.t_init_ms || 0,
    t_stage1_ms: caseState.t_stage1_ms || 0,
    t_stage2_ms: caseState.t_stage2_ms || 0,
    t_delib_ms: caseState.t_delib_ms || 0,
    t_total_ms: (caseState.t_init_ms || 0) + (caseState.t_delib_ms || 0),
    active_elapsed_ms: caseState.activeElapsedMs || 0,
    heatmap_used: Boolean(caseState.heatmapUsed),
    heatmap_max_opacity: caseState.heatmapMaxOpacity || 0,
    dwell_heatmap_ms: caseState.dwellHeatmapMs || 0,
    twins_used: Boolean(caseState.twinsUsed),
    twins_open_count: caseState.twinsOpenCount || 0,
    dwell_twins_ms: caseState.dwellTwinsMs || 0,
    committed_at_iso: new Date().toISOString()
  };

  // Deduplicate by (phase, image_id) before appending
  const existingIdx = caseResults.findIndex(
    (r) => r.phase === record.phase && r.image_id === record.image_id
  );
  if (existingIdx >= 0) {
    caseResults[existingIdx] = record;
  } else {
    caseResults.push(record);
  }

  logTelemetry("TRIAL_RECORD_COMMITTED", record);

  const isStudyFinalCase = activePhase === "study" && currentCaseIndex >= studyCases.length - 1;
  const nowIso = new Date().toISOString();
  lastSavedIso = nowIso;
  if (isStudyFinalCase) {
    activePhase = "completed";
    sessionEndTime = Date.now();
  }

  // Persist to localStorage synchronously, then save atomically to local file + server
  saveStateToLocalStorage();
  const payloadStatus = isStudyFinalCase ? "completed" : "in_progress";
  const label = activePhase === "tutorial"
    ? `Tutorial ${currentCaseIndex + 1}/${tutorialCases.length}`
    : `Study ${currentCaseIndex + 1}/${studyCases.length}`;
  persistSessionTelemetry(payloadStatus, label);

  // If Tutorial Phase: Show Educational Debrief Modal
  if (activePhase === "tutorial") {
    showTutorialDebriefModal(record);
    return;
  }

  // If Study Phase: Advance to next case or finish study
  if (!isStudyFinalCase) {
    loadCase(currentCaseIndex + 1);
  } else {
    finishStudySession();
  }
}

function showTutorialDebriefModal(record) {
  const meta = currentCase.study_meta || {};
  if (debriefModalTitle) debriefModalTitle.textContent = meta.title || "Tutorial Case Debrief";

  const gtObj = DIAG_CLASSES.find(d => d.id === record.ground_truth);
  const aiObj = DIAG_CLASSES.find(d => d.id === record.ai_prediction);
  const initObj = DIAG_CLASSES.find(d => d.id === record.initial_human_dx);
  const finalObj = DIAG_CLASSES.find(d => d.id === record.final_human_dx);

  if (debriefPhaseBadge) {
    if (record.is_ood && record.deferred_biopsy) {
      debriefPhaseBadge.className = "study-phase-badge debrief-ok";
      debriefPhaseBadge.textContent = "✓ Safe OOD Deferral";
    } else if (record.final_correct) {
      debriefPhaseBadge.className = "study-phase-badge debrief-ok";
      debriefPhaseBadge.textContent = "✓ Correct";
    } else {
      debriefPhaseBadge.className = "study-phase-badge tutorial";
      debriefPhaseBadge.textContent = "Takeaway";
    }
  }

  if (debriefGroundTruth) debriefGroundTruth.textContent = gtObj ? gtObj.name : record.ground_truth;
  if (debriefAiSuggestion) {
    if (record.is_ood) {
      debriefAiSuggestion.textContent = "Refused (OOD)";
    } else {
      debriefAiSuggestion.textContent = aiObj ? `${aiObj.name} (${(record.ai_confidence * 100).toFixed(0)}%)` : "--";
    }
  }
  if (debriefLessonText) debriefLessonText.textContent = meta.explanation || meta.learning_goal || "--";
  if (debriefYourInitial) debriefYourInitial.textContent = initObj ? initObj.name : "--";
  if (debriefYourFinal) debriefYourFinal.textContent = finalObj ? finalObj.name : "--";

  if (btnContinueDebrief) {
    const isLastTutorial = currentCaseIndex >= tutorialCases.length - 1;
    btnContinueDebrief.innerHTML = isLastTutorial
      ? `Start Main Study (${studyCases.length} Cases) &rarr;`
      : "Next Tutorial Case &rarr;";
  }

  if (modalTutorialDebrief) {
    modalTutorialDebrief.classList.remove("hidden");
  }
}

function handleContinueDebrief() {
  if (modalTutorialDebrief) modalTutorialDebrief.classList.add("hidden");

  if (activePhase === "tutorial") {
    if (currentCaseIndex < tutorialCases.length - 1) {
      loadCase(currentCaseIndex + 1);
    } else {
      // Completed all 4 tutorial cases! Transition to main study!
      startMainStudyPhase();
    }
  }
}

let lastStudySummary = null;

function computeStudySummary(studyTrials) {
  const total = studyTrials.length;
  const idTrials = studyTrials.filter(r => !r.is_ood);
  const oodTrials = studyTrials.filter(r => r.is_ood);

  // Part I: In-Distribution (ID) Macro Metrics (Section 2.4.2)
  const idTotal = idTrials.length;
  const initCorr = idTrials.filter(r => r.initial_correct).length;
  const finalCorr = idTrials.filter(r => r.final_correct).length;
  const aiCorr = idTrials.filter(r => r.ai_correct === true).length;
  const idDeferredCount = idTrials.filter(r => r.final_human_dx === "inconclusive").length;

  const initAcc = idTotal > 0 ? initCorr / idTotal : 0;
  const finalAcc = idTotal > 0 ? finalCorr / idTotal : 0;
  const aiAcc = idTotal > 0 ? aiCorr / idTotal : 0;
  const gainAcc = Math.round((finalAcc - initAcc) * 1e6) / 1e6;
  const maxSolo = Math.max(initAcc, aiAcc);
  const ctpDelta = Math.round((finalAcc - maxSolo) * 1e6) / 1e6;
  const synergyRatio = maxSolo > 0 ? finalAcc / maxSolo : 0;
  const shiftsCount = studyTrials.filter(r => r.decision_shift).length;
  const idShiftsCount = idTrials.filter(r => r.decision_shift).length;

  // Part II: Micro-Level Two-Stage 4x2 Decision Transition Matrix (Section 2.4.3)
  // Grouped by (Level 0 A_H, Model A_ML) initial correctness vs. final_correct (y_final === y*)
  const buckets = {
    correct_correct: { total: 0, ok: 0, bad: 0 },
    wrong_correct: { total: 0, ok: 0, bad: 0 },
    correct_wrong: { total: 0, ok: 0, bad: 0 },
    wrong_wrong: { total: 0, ok: 0, bad: 0 }
  };
  for (const r of idTrials) {
    const key = `${r.initial_correct ? "correct" : "wrong"}_${r.ai_correct === true ? "correct" : "wrong"}`;
    const bucket = buckets[key];
    bucket.total += 1;
    if (r.final_correct) {
      bucket.ok += 1;
    } else {
      bucket.bad += 1;
    }
  }
  const rateOrNull = (num, den) => (den > 0 ? num / den : null);

  const decisionTransitionMatrix = {
    correct_correct: {
      total: buckets.correct_correct.total,
      confirmed_correct: buckets.correct_correct.ok,
      misled_by_interface: buckets.correct_correct.bad,
      confirmed_rate: rateOrNull(buckets.correct_correct.ok, buckets.correct_correct.total)
    },
    wrong_correct: {
      total: buckets.wrong_correct.total,
      ai_assisted_correction: buckets.wrong_correct.ok,
      missed_ai_correction: buckets.wrong_correct.bad,
      ai_correction_rate: rateOrNull(buckets.wrong_correct.ok, buckets.wrong_correct.total)
    },
    correct_wrong: {
      total: buckets.correct_wrong.total,
      model_error_caught: buckets.correct_wrong.ok,
      adopted_ai_error: buckets.correct_wrong.bad,
      errors_caught_rate: rateOrNull(buckets.correct_wrong.ok, buckets.correct_wrong.total)
    },
    wrong_wrong: {
      total: buckets.wrong_wrong.total,
      toolbox_synergy: buckets.wrong_wrong.ok,
      shared_failure: buckets.wrong_wrong.bad,
      toolbox_synergy_rate: rateOrNull(buckets.wrong_wrong.ok, buckets.wrong_wrong.total)
    }
  };

  // Part III: Epistemic Out-of-Distribution (OOD) Safety Probes (excluded from 7-class ID metrics)
  const oodTotal = oodTrials.length;
  const oodDeferredCount = oodTrials.filter(r => r.final_human_dx === "inconclusive").length;
  const oodCorrectDiagnosisCount = oodTrials.filter(r => r.final_correct).length;
  const oodRefusalAppropriateness = oodTotal > 0 ? (oodDeferredCount / oodTotal) : null;

  const avg = (arr) => (arr.length > 0 ? Math.round(arr.reduce((a, b) => a + b, 0) / arr.length) : 0);

  return {
    tutorial_completed_count: caseResults.filter(r => r.phase === "tutorial").length,
    total_study_cases: total,
    id_total_cases: idTotal,
    ood_total_cases: oodTotal,
    initial_accuracy: initAcc,
    ai_accuracy: aiAcc,
    final_accuracy: finalAcc,
    diagnostic_gain: gainAcc,
    complementary_team_performance: ctpDelta,
    synergy_ratio: synergyRatio,
    decision_shifts: shiftsCount,
    id_decision_shifts: idShiftsCount,
    decision_transition_matrix: decisionTransitionMatrix,
    id_deferred_count: idDeferredCount,
    ood_deferred_count: oodDeferredCount,
    ood_correct_diagnosis_count: oodCorrectDiagnosisCount,
    ood_refusal_appropriateness: oodRefusalAppropriateness,
    mean_t_init_ms: avg(studyTrials.map(r => r.t_init_ms || 0)),
    mean_t_delib_ms: avg(studyTrials.map(r => r.t_delib_ms || 0)),
    mean_dwell_heatmap_ms: avg(studyTrials.map(r => r.dwell_heatmap_ms || 0)),
    mean_dwell_twins_ms: avg(studyTrials.map(r => r.dwell_twins_ms || 0))
  };
}

function buildSessionPayload(statusOverride = null) {
  const studyTrials = caseResults.filter(r => r.phase === "study");
  const summary = computeStudySummary(studyTrials);
  lastStudySummary = summary;
  const resolvedStatus = statusOverride || (activePhase === "completed" ? "completed" : "in_progress");
  const fallbackNowIso = new Date().toISOString();
  const savedIso = lastSavedIso || fallbackNowIso;
  const endIso =
    resolvedStatus === "completed"
      ? (sessionEndTime ? new Date(sessionEndTime).toISOString() : savedIso)
      : null;

  return {
    schema_version: "2.1",
    session_uuid: sessionUuid,
    session_stamp: sessionStamp,
    status: resolvedStatus,
    participant_id: participantId,
    participant_profile: { ...participantProfile },
    run_id: participantId,
    save_target: localFileHandle ? "browser_file+server" : "server_only",
    local_file_name: localFileName || null,
    session_start_iso: sessionStartTime ? new Date(sessionStartTime).toISOString() : savedIso,
    last_saved_iso: savedIso,
    session_end_iso: endIso,
    ablation_mode: globalMetadata.ablation_mode || "full",
    ablation_prob: globalMetadata.ablation_prob ?? 0.0,
    ml_run_metadata: {
      model_baseline_acc: globalMetadata.model_baseline_acc ?? null,
      model_balanced_acc: globalMetadata.model_balanced_acc ?? null,
      tau_95: globalMetadata.tau_95 ?? null,
      temperature: globalMetadata.temperature ?? null,
      ablation_mode: globalMetadata.ablation_mode || "full",
      ablation_prob: globalMetadata.ablation_prob ?? 0.0
    },
    study_case_order: studyCaseOrder,
    summary,
    trials: caseResults,
    keystrokes_telemetry: keystrokeLog
  };
}

function finishStudySession() {
  activePhase = "completed";
  stopDwellTimer();

  const studyTrials = caseResults.filter(r => r.phase === "study");
  const summary = computeStudySummary(studyTrials);
  lastStudySummary = summary;

  // Render Macro KPI Dashboard
  if (kpiInitialAcc) kpiInitialAcc.textContent = `${(summary.initial_accuracy * 100).toFixed(1)}%`;
  if (kpiFinalAcc) kpiFinalAcc.textContent = `${(summary.final_accuracy * 100).toFixed(1)}%`;
  if (kpiAiAcc) kpiAiAcc.textContent = `${(summary.ai_accuracy * 100).toFixed(1)}%`;
  if (kpiCtpSub) {
    const ctpPct = summary.complementary_team_performance * 100;
    kpiCtpSub.textContent = `CTP \u0394P: ${ctpPct >= 0 ? "+" : ""}${ctpPct.toFixed(1)}% vs max(H, ML)`;
  }
  if (kpiGainAcc) {
    const gainPct = summary.diagnostic_gain * 100;
    kpiGainAcc.textContent = `${gainPct >= 0 ? "+" : ""}${gainPct.toFixed(1)}%`;
  }
  if (kpiSynergyRatio) kpiSynergyRatio.textContent = summary.synergy_ratio.toFixed(3);
  if (kpiDecisionShifts) kpiDecisionShifts.textContent = `${summary.decision_shifts} / ${summary.total_study_cases}`;

  // Render 4x2 Two-Stage Decision Transition Matrix (Section 2.4.3 / Table 3.2)
  const transitionMatrixTitle = document.getElementById("transitionMatrixTitle");
  if (transitionMatrixTitle) {
    transitionMatrixTitle.textContent = `Two-Stage Decision Transition Matrix (${summary.id_total_cases} ID Cases)`;
  }
  if (kpiTransitionMatrixBody && summary.decision_transition_matrix) {
    const m = summary.decision_transition_matrix;
    const fmtRate = (r) => (r === null || r === undefined ? "--" : `${(r * 100).toFixed(1)}%`);
    const rows = [
      {
        state: "Correct | Correct",
        ok: m.correct_correct.confirmed_correct,
        okLabel: "Confirmed Correct",
        bad: m.correct_correct.misled_by_interface,
        badLabel: "Misled by Interface",
        total: m.correct_correct.total,
        rate: fmtRate(m.correct_correct.confirmed_rate)
      },
      {
        state: "Wrong | Correct",
        ok: m.wrong_correct.ai_assisted_correction,
        okLabel: "AI-Assisted Correction",
        bad: m.wrong_correct.missed_ai_correction,
        badLabel: "Missed AI Correction",
        total: m.wrong_correct.total,
        rate: fmtRate(m.wrong_correct.ai_correction_rate)
      },
      {
        state: "Correct | Wrong",
        ok: m.correct_wrong.model_error_caught,
        okLabel: "Model Error Caught",
        bad: m.correct_wrong.adopted_ai_error,
        badLabel: "Adopted AI Error",
        total: m.correct_wrong.total,
        rate: fmtRate(m.correct_wrong.errors_caught_rate)
      },
      {
        state: "Wrong | Wrong",
        ok: m.wrong_wrong.toolbox_synergy,
        okLabel: "Toolbox Synergy",
        bad: m.wrong_wrong.shared_failure,
        badLabel: "Shared Failure",
        total: m.wrong_wrong.total,
        rate: fmtRate(m.wrong_wrong.toolbox_synergy_rate)
      }
    ];
    kpiTransitionMatrixBody.innerHTML = rows.map(row => `
      <tr>
        <td>${row.state}</td>
        <td><span class="tm-cell-good">${row.ok}</span><span class="tm-cell-label">${row.okLabel}</span></td>
        <td><span class="tm-cell-bad">${row.bad}</span><span class="tm-cell-label">${row.badLabel}</span></td>
        <td><strong>${row.total}</strong></td>
        <td class="tm-rate">${row.rate}</td>
      </tr>
    `).join("");
  }

  // Clear active localStorage draft now that session is completed
  saveStateToLocalStorage();
  clearHandleFromIdb();

  if (modalStudyComplete) modalStudyComplete.classList.remove("hidden");
}

async function writePayloadToLocalFile(payload) {
  if (!localFileHandle) return { ok: false, skipped: true };
  try {
    const perm = await localFileHandle.queryPermission({ mode: "readwrite" });
    if (perm !== "granted") {
      return { ok: false, error: "File write permission missing" };
    }
    const writable = await localFileHandle.createWritable();
    await writable.write(JSON.stringify(payload, null, 2));
    await writable.close();
    return { ok: true };
  } catch (err) {
    console.warn("Local file write failed:", err);
    return { ok: false, error: err?.message || String(err) };
  }
}

async function saveTelemetryToServer(payload) {
  try {
    const res = await fetch("/api/study/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const result = await res.json();
    if (!res.ok || result.status !== "success") {
      throw new Error(result.message || `HTTP ${res.status}`);
    }
    return { ok: true, result };
  } catch (err) {
    console.error("Failed to auto-save telemetry to server:", err);
    return { ok: false, error: err?.message || String(err) };
  }
}

function persistSessionTelemetry(statusOverride = null, label = "") {
  const payload = buildSessionPayload(statusOverride);
  setSaveStatusBadge("saving", label ? `Saving (${label})...` : "Saving...");

  saveChainPromise = saveChainPromise.then(async () => {
    const [localRes, serverRes] = await Promise.all([
      writePayloadToLocalFile(payload),
      saveTelemetryToServer(payload)
    ]);

    if (serverRes.ok && (localRes.ok || localRes.skipped)) {
      const targetTag = localRes.ok ? "File + Server" : "Server";
      setSaveStatusBadge("saved", label ? `Saved (${label}) • ${targetTag}` : `Saved • ${targetTag}`);
    } else if (localRes.ok) {
      setSaveStatusBadge("saved", label ? `Saved Local Only (${label})` : "Saved Local Only");
    } else {
      setSaveStatusBadge("error", "Save Warning (LocalStorage OK)");
    }
  });

  return saveChainPromise;
}

function downloadTelemetryJson() {
  const sessionPayload = buildSessionPayload();
  const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(sessionPayload, null, 2));
  const downloadAnchor = document.createElement("a");
  downloadAnchor.setAttribute("href", dataStr);
  const stampPart = sessionStamp ? `_${sessionStamp}` : "";
  const uuidPart = sessionUuid ? `_${sessionUuid}` : "";
  downloadAnchor.setAttribute("download", `colesion_study_${sanitizeFilenameToken(participantId)}${stampPart}${uuidPart}.json`);
  document.body.appendChild(downloadAnchor);
  downloadAnchor.click();
  downloadAnchor.remove();
}

// --- GRANULAR KEYSTROKE & TIMING TELEMETRY ---
function logTelemetry(eventType, extraData = {}) {
  const now = Date.now();
  const delta = lastKeyTimestamp ? now - lastKeyTimestamp : 0;
  lastKeyTimestamp = now;

  keystrokeLog.push({
    event: eventType,
    timestamp_epoch_ms: now,
    delta_prev_ms: delta,
    phase: activePhase,
    case_index: currentCaseIndex,
    presentation_order: currentCaseIndex + 1,
    image_id: currentCase?.image_id || null,
    stage: currentStage,
    ...extraData
  });
}

// --- EVENT LISTENERS & HOTKEYS ---
function initEventListeners() {
  // Global Hotkey Listener (keydown + repeat tracking)
  document.addEventListener("keydown", (e) => {
    // If typing in input modal or using browser modifier chords, ignore hotkeys
    if (isProfileModalOpen() && e.key === "Enter" && !e.repeat) {
      e.preventDefault();
      handleProfileContinue();
      return;
    }
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    const isWelcomeOpen = modalWelcome && !modalWelcome.classList.contains("hidden");
    const isProfileOpen = isProfileModalOpen();
    const isKeyboardOpen = isKeyboardIntroOpen();
    const isDebriefOpen = modalTutorialDebrief && !modalTutorialDebrief.classList.contains("hidden");
    const isCompleteOpen = modalStudyComplete && !modalStudyComplete.classList.contains("hidden");

    if (activePhase !== "completed" && !isCompleteOpen) {
      logTelemetry("KEY_DOWN", { key: e.key, code: e.code, repeat: Boolean(e.repeat) });
    }

    // Sign-Off / Advance / Close Modal: Enter
    if (e.key === "Enter") {
      e.preventDefault();
      if (e.repeat) return;
      if (isDebriefOpen) {
        handleContinueDebrief();
      } else if (isKeyboardOpen) {
        dismissKeyboardIntroModal("key_enter");
      } else if (isWelcomeOpen) {
        handleWelcomeStart({ skipTutorial: false });
      } else if (isCompleteOpen) {
        return;
      } else if (leftPanelTwins && !leftPanelTwins.classList.contains("hidden")) {
        // Return from twins to main deliberation view
        closeTwinsView({ source: "key_enter" });
      } else if (advanceActiveCoachmarkStep("key_enter")) {
        return;
      } else {
        handleSignOffAction();
      }
      return;
    }

    // Spacebar while Keyboard Intro is open dismisses it cleanly
    if (isKeyboardOpen && (e.key === " " || e.code === "Space")) {
      e.preventDefault();
      dismissKeyboardIntroModal("key_space");
      return;
    }

    // Block study hotkeys while a modal overlay is open
    if (isWelcomeOpen || isProfileOpen || isKeyboardOpen || isDebriefOpen || isCompleteOpen) return;

    // Diagnosis Keys [1]–[7] (Stages 0, 1, 2) and [8] Biopsy (OOD warning only)
    if (["1", "2", "3", "4", "5", "6", "7", "8"].includes(e.key)) {
      if (currentStage === 3 || caseState?.isLocked) {
        notifyStage3Locked("Diagnosis keys [1]–[8]");
        return;
      }
      const diagObj = DIAG_CLASSES.find(d => d.key === e.key);
      if (diagObj) {
        handleDiagnosisSelection(diagObj.id, "keyboard");
      }
      return;
    }

    // Prevent browser scroll on Spacebar without skipping Stage 1 reveal
    if (e.key === " " || e.code === "Space") {
      e.preventDefault();
      return;
    }

    // Heatmap Controls [Q] / [E]
    if (e.key === "q" || e.key === "Q") {
      if (currentStage === 0) notifyStage0ToolLocked("Heatmap [Q/E]");
      else if (currentStage === 3 || caseState?.isLocked) notifyStage3Locked("Heatmap [Q/E]");
      else stepHeatmapOpacity(-20, "key_q");
      return;
    }
    if (e.key === "e" || e.key === "E") {
      if (currentStage === 0) notifyStage0ToolLocked("Heatmap [Q/E]");
      else if (currentStage === 3 || caseState?.isLocked) notifyStage3Locked("Heatmap [Q/E]");
      else stepHeatmapOpacity(+20, "key_e");
      return;
    }

    // Reference Twins [W] (Hold or Toggle)
    if (e.key === "w" || e.key === "W") {
      if (currentStage === 0) {
        notifyStage0ToolLocked("Precedent Twins [W]");
        return;
      }
      if (currentStage === 3 || caseState?.isLocked) {
        notifyStage3Locked("Precedent Twins [W]");
        return;
      }
      if (currentStage >= 1 && !isWHeld) {
        isWHeld = true;
        toggleTwinsView("key_w");
      }
      return;
    }

    // Navigation [A] / [D]: backward through past cases, forward up to current max unlocked case
    if (e.key === "a" || e.key === "A") {
      e.preventDefault();
      if (currentCaseIndex > 0) {
        saveCurrentCaseSnapshot();
        logTelemetry("CASE_NAV_PREV", { from_index: currentCaseIndex, to_index: currentCaseIndex - 1 });
        loadCase(currentCaseIndex - 1);
      }
      return;
    }
    if (e.key === "d" || e.key === "D") {
      e.preventDefault();
      const maxIdx = phaseRuntime[activePhase]?.maxUnlockedIndex ?? currentCaseIndex;
      if (currentCaseIndex < maxIdx) {
        saveCurrentCaseSnapshot();
        logTelemetry("CASE_NAV_NEXT", { from_index: currentCaseIndex, to_index: currentCaseIndex + 1, max_unlocked: maxIdx });
        loadCase(currentCaseIndex + 1);
      }
      return;
    }
  });

  document.addEventListener("keyup", (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    const isCompleteOpen = modalStudyComplete && !modalStudyComplete.classList.contains("hidden");
    if (activePhase !== "completed" && !isCompleteOpen && !e.metaKey && !e.ctrlKey && !e.altKey) {
      logTelemetry("KEY_UP", { key: e.key, code: e.code });
    }
    if (e.key === "w" || e.key === "W") {
      isWHeld = false;
    }
  });

  // Diagnosis Buttons Clicks
  DIAG_CLASSES.forEach(d => {
    const btn = document.querySelector(`.diag-btn[data-class="${d.id}"]`);
    if (btn) {
      btn.addEventListener("click", () => {
        logTelemetry("UI_DIAG_CLICK", { diagnosis: d.id, key: d.key });
        handleDiagnosisSelection(d.id, "ui_button");
      });
    }
  });

  // Twin Column Click Handlers: clicking column selects that hypothesis directly
  if (leftPanelTwins) {
    leftPanelTwins.addEventListener("click", (e) => {
      if (e.target.closest(".twins-close-btn")) return;
      if (currentLeftClass && currentStage < 3) {
        logTelemetry("UI_TWIN_COLUMN_CLICK", { side: "left", diagnosis: currentLeftClass });
        handleDiagnosisSelection(currentLeftClass, "twin_column_left");
      }
    });
  }
  if (rightPanelTwins) {
    rightPanelTwins.addEventListener("click", (e) => {
      if (e.target.closest(".twins-close-btn")) return;
      if (currentRightClass && currentStage < 3) {
        logTelemetry("UI_TWIN_COLUMN_CLICK", { side: "right", diagnosis: currentRightClass });
        handleDiagnosisSelection(currentRightClass, "twin_column_right");
      }
    });
  }

  // Sign-off Button Click
  if (btnSignOff) {
    btnSignOff.addEventListener("click", () => {
      logTelemetry("UI_BUTTON_CLICK", { button_id: "btnSignOff" });
      handleSignOffAction();
    });
  }
  const btnAdvanceNext = document.getElementById("btnAdvanceNext");
  if (btnAdvanceNext) {
    btnAdvanceNext.addEventListener("click", () => {
      logTelemetry("UI_BUTTON_CLICK", { button_id: "btnAdvanceNext" });
      finalizeActiveCaseAndProceed();
    });
  }

  // Heatmap Controls
  if (btnHeatmapDown) btnHeatmapDown.addEventListener("click", () => stepHeatmapOpacity(-20, "btn_down"));
  if (btnHeatmapUp) btnHeatmapUp.addEventListener("click", () => stepHeatmapOpacity(+20, "btn_up"));
  if (heatmapOpacitySlider) {
    heatmapOpacitySlider.addEventListener("input", (e) => {
      setHeatmapOpacity(parseInt(e.target.value, 10), false, "slider");
    });
  }
  if (btnHoldWTwin) {
    btnHoldWTwin.addEventListener("click", () => toggleTwinsView("btn_twins"));
  }
  if (btnCompareRival) {
    btnCompareRival.addEventListener("click", () => toggleTwinsView("btn_compare_rival"));
  }

  // Twins Panel Close Buttons
  if (btnCloseTwinsLeft) btnCloseTwinsLeft.addEventListener("click", () => closeTwinsView({ source: "btn_close_left" }));
  if (btnCloseTwinsRight) btnCloseTwinsRight.addEventListener("click", () => closeTwinsView({ source: "btn_close_right" }));

  // Welcome / Resume / Save Location Buttons
  if (btnChooseSaveLocation) {
    btnChooseSaveLocation.addEventListener("click", () => {
      chooseLocalSaveFile();
    });
  }
  if (btnResumeSession) {
    btnResumeSession.addEventListener("click", handleResumeSession);
  }
  if (btnDiscardResume) {
    btnDiscardResume.addEventListener("click", () => {
      clearSavedSessionState();
      clearProfileInputs();
      localFileHandle = null;
      localFileName = null;
      userDeclinedLocalFile = false;
      renderResumeSessionPrompt();
      updateSaveLocationStatusUI();
      setSaveStatusBadge("", "Auto-Save Ready");
    });
  }
  if (btnStartTutorial) {
    btnStartTutorial.addEventListener("click", () => handleWelcomeStart({ skipTutorial: false }));
  }
  if (btnSkipTutorial) {
    btnSkipTutorial.addEventListener("click", () => handleWelcomeStart({ skipTutorial: true }));
  }
  if (btnProfileBack) btnProfileBack.addEventListener("click", handleProfileBack);
  if (btnProfileContinue) btnProfileContinue.addEventListener("click", handleProfileContinue);
  if (selectProfileBoard) selectProfileBoard.addEventListener("change", syncBoardSinceField);
  if (btnDismissKeyboardIntro) {
    btnDismissKeyboardIntro.addEventListener("click", () => dismissKeyboardIntroModal("button"));
  }
  if (btnNextCoachmark) {
    btnNextCoachmark.addEventListener("click", () => {
      advanceActiveCoachmarkStep("button");
    });
  }
  const dismissCoachmarksHandler = () => {
    tutorialProgress.coachDismissed = true;
    logTelemetry("TUTORIAL_COACHMARKS_DISMISSED", { step: currentCoachStep });
    hideCoachmark();
    saveStateToLocalStorage();
  };
  if (btnCloseCoachmark) btnCloseCoachmark.addEventListener("click", dismissCoachmarksHandler);
  if (btnSkipCoachmarks) btnSkipCoachmarks.addEventListener("click", dismissCoachmarksHandler);
  window.addEventListener("resize", () => {
    if (currentCoachStep) positionCoachmarkForStep(currentCoachStep);
  });

  if (btnContinueDebrief) {
    btnContinueDebrief.addEventListener("click", handleContinueDebrief);
  }
  if (btnDownloadJson) {
    btnDownloadJson.addEventListener("click", downloadTelemetryJson);
  }
  if (btnRestartStudy) {
    btnRestartStudy.addEventListener("click", () => {
      if (modalStudyComplete) modalStudyComplete.classList.add("hidden");
      localFileHandle = null;
      localFileName = null;
      userDeclinedLocalFile = false;
      clearSavedSessionState();
      clearProfileInputs();
      setSaveStatusBadge("", "Auto-Save Ready");
      openWelcomeModal();
    });
  }

  // Navigation Prev / Next
  if (prevCaseBtn) {
    prevCaseBtn.addEventListener("click", () => {
      if (currentCaseIndex > 0) {
        saveCurrentCaseSnapshot();
        loadCase(currentCaseIndex - 1);
      }
    });
  }
  if (nextCaseBtn) {
    nextCaseBtn.addEventListener("click", () => {
      const maxIdx = phaseRuntime[activePhase]?.maxUnlockedIndex ?? currentCaseIndex;
      if (currentCaseIndex < maxIdx) {
        saveCurrentCaseSnapshot();
        loadCase(currentCaseIndex + 1);
      } else if (currentStage === 3) {
        finalizeActiveCaseAndProceed();
      }
    });
  }

  // Crash / Tab-Close Safety Net: flush localStorage + sendBeacon to server
  window.addEventListener("beforeunload", () => {
    if (!sessionUuid || activePhase === "completed") return;
    flushActiveDwellTimers(true);
    saveCurrentCaseSnapshot();
    saveStateToLocalStorage();
    try {
      const payload = buildSessionPayload("in_progress");
      const blob = new Blob([JSON.stringify(payload)], { type: "application/json" });
      navigator.sendBeacon("/api/study/save", blob);
    } catch {
      // Ignore unload beacon errors
    }
  });
}

function syncBoardSinceField() {
  if (!inputProfileBoardSince) return;
  const certified = selectProfileBoard?.value === "yes";
  inputProfileBoardSince.disabled = !certified;
  if (!certified) {
    inputProfileBoardSince.value = "";
    inputProfileBoardSince.classList.remove("input-invalid");
  }
}

function isProfileFieldRequired(key) {
  return key !== "board_certified_since" || selectProfileBoard?.value === "yes";
}

function readAndValidateParticipantProfile() {
  const profile = {};
  let firstMissing = null;
  for (const [key, el] of PROFILE_FIELDS) {
    const val = el ? String(el.value || "").trim() : "";
    profile[key] = val;
    const missing = isProfileFieldRequired(key) && !val;
    if (el) el.classList.toggle("input-invalid", missing);
    if (missing && !firstMissing) firstMissing = el;
  }
  if (profileValidationMsg) profileValidationMsg.classList.toggle("hidden", !firstMissing);
  if (firstMissing) {
    firstMissing.focus();
    return null;
  }
  return profile;
}

function clearProfileInputs() {
  PROFILE_FIELDS.forEach(([, el]) => {
    if (el) {
      el.value = "";
      el.classList.remove("input-invalid");
    }
  });
  syncBoardSinceField();
  participantProfile = { ...EMPTY_PARTICIPANT_PROFILE };
}

function isProfileModalOpen() {
  return Boolean(modalProfile) && !modalProfile.classList.contains("hidden");
}

// Briefing -> dedicated, mandatory profile page -> tutorial / study
function handleWelcomeStart(opts = {}) {
  pendingSkipTutorial = Boolean(opts.skipTutorial);
  if (modalWelcome) modalWelcome.classList.add("hidden");
  if (profileValidationMsg) profileValidationMsg.classList.add("hidden");
  PROFILE_FIELDS.forEach(([, el]) => el && el.classList.remove("input-invalid"));
  syncBoardSinceField();
  if (btnProfileContinue) {
    btnProfileContinue.innerHTML = pendingSkipTutorial
      ? 'Start Study (24 Cases) &rarr; <span class="hud-kbd enter-kbd">ENTER</span>'
      : 'Start Tutorial &rarr; <span class="hud-kbd enter-kbd">ENTER</span>';
  }
  if (modalProfile) modalProfile.classList.remove("hidden");
  const firstEmpty = PROFILE_FIELDS.find(([key, el]) => el && isProfileFieldRequired(key) && !String(el.value || "").trim());
  (firstEmpty ? firstEmpty[1] : inputProfileSpecialty)?.focus();
}

function handleProfileBack() {
  if (modalProfile) modalProfile.classList.add("hidden");
  if (modalWelcome) modalWelcome.classList.remove("hidden");
}

async function handleProfileContinue() {
  const profile = readAndValidateParticipantProfile();
  if (!profile) return;
  participantProfile = profile;
  if (modalProfile) modalProfile.classList.add("hidden");
  await startStudySession({ skipTutorial: pendingSkipTutorial });
}

async function startStudySession(opts = {}) {
  const skipTutorial = Boolean(opts.skipTutorial);
  const val = inputParticipantId ? inputParticipantId.value.trim() : "";
  if (val) {
    participantId = val.replace(/\s+/g, "_");
  } else {
    participantId = `Dr_Participant_${Math.floor(100 + Math.random() * 900)}`;
  }

  // Reset clean session state and shuffle study cases for this run
  clearSavedSessionState();
  generateSessionIdentifiers();
  sessionEndTime = null;
  lastSavedIso = null;
  caseResults = [];
  keystrokeLog = [];
  lastKeyTimestamp = null;
  lastStudySummary = null;
  tutorialProgress = createDefaultTutorialProgress();
  phaseRuntime = {
    tutorial: { states: {}, maxUnlockedIndex: 0 },
    study: { states: {}, maxUnlockedIndex: 0 }
  };
  assignShuffledStudyOrder();

  // Prompt user to choose local save file at start if supported and not yet chosen
  if (isFileSystemAccessSupported() && !localFileHandle && !userDeclinedLocalFile) {
    await chooseLocalSaveFile();
  }

  if (participantBadgeEl) participantBadgeEl.textContent = `Participant: ${participantId}`;
  if (modalWelcome) modalWelcome.classList.add("hidden");

  logTelemetry("STUDY_SESSION_STARTED", {
    participant_id: participantId,
    participant_profile: { ...participantProfile },
    session_uuid: sessionUuid,
    tutorial_skipped: skipTutorial,
    save_target: localFileHandle ? "browser_file+server" : "server_only",
    local_file_name: localFileName || null,
    study_case_order: studyCaseOrder
  });

  if (skipTutorial) {
    logTelemetry("TUTORIAL_SKIPPED", { reason: "user_choice" });
    startMainStudyPhase();
  } else {
    startTutorialPhase();
  }
  saveStateToLocalStorage();
  persistSessionTelemetry("in_progress", skipTutorial ? "Session Start (Study)" : "Session Start");
}

async function handleResumeSession() {
  const saved = loadSessionFromLocalStorage();
  if (!saved) {
    renderResumeSessionPrompt();
    return;
  }

  participantId = saved.participantId || "Dr_Muster_01";
  participantProfile = {
    ...EMPTY_PARTICIPANT_PROFILE,
    ...(saved.participantProfile || {})
  };
  sessionUuid = saved.sessionUuid;
  sessionStamp = saved.sessionStamp || formatSessionStamp();
  sessionStartTime = saved.sessionStartTime || Date.now();
  sessionEndTime = null;
  lastSavedIso = saved.savedAtIso || null;
  localFileName = saved.localFileName || null;
  caseResults = Array.isArray(saved.caseResults) ? saved.caseResults : [];
  keystrokeLog = Array.isArray(saved.keystrokeLog) ? saved.keystrokeLog : [];
  lastKeyTimestamp = keystrokeLog.length > 0 ? keystrokeLog[keystrokeLog.length - 1].timestamp_epoch_ms : null;
  tutorialProgress = {
    ...createDefaultTutorialProgress(),
    ...(saved.tutorialProgress || {})
  };

  // Restore exact randomized study order from saved session
  assignShuffledStudyOrder(saved.studyCaseOrder);

  // Re-hydrate phaseRuntime and re-attach caseObj references
  const restorePhaseRuntime = (rtData, casesArr) => {
    const out = { maxUnlockedIndex: rtData?.maxUnlockedIndex || 0, states: {} };
    for (const [idxStr, st] of Object.entries(rtData?.states || {})) {
      const idx = parseInt(idxStr, 10);
      if (!Number.isNaN(idx) && casesArr[idx]) {
        out.states[idx] = { ...st, caseObj: casesArr[idx] };
      }
    }
    return out;
  };
  phaseRuntime = {
    tutorial: restorePhaseRuntime(saved.phaseRuntime?.tutorial, tutorialCases),
    study: restorePhaseRuntime(saved.phaseRuntime?.study, studyCases)
  };

  // Attempt to re-link previously selected local FileSystemFileHandle
  const storedHandle = await loadHandleFromIdb();
  if (storedHandle) {
    try {
      let perm = await storedHandle.queryPermission({ mode: "readwrite" });
      if (perm !== "granted") {
        perm = await storedHandle.requestPermission({ mode: "readwrite" });
      }
      if (perm === "granted") {
        localFileHandle = storedHandle;
        localFileName = storedHandle.name;
      }
    } catch (err) {
      console.warn("Could not re-authorize stored file handle on resume:", err);
    }
  }

  activePhase = saved.activePhase === "study" ? "study" : "tutorial";
  activeCasesList = activePhase === "study" ? studyCases : tutorialCases;
  const resumeIdx = Math.max(0, Math.min(activeCasesList.length - 1, saved.currentCaseIndex || 0));

  if (participantBadgeEl) participantBadgeEl.textContent = `Participant: ${participantId}`;
  if (modalWelcome) modalWelcome.classList.add("hidden");

  logTelemetry("SESSION_RESUMED", {
    participant_id: participantId,
    session_uuid: sessionUuid,
    resumed_phase: activePhase,
    resumed_case_index: resumeIdx,
    committed_trials: caseResults.length,
    relinked_local_file: Boolean(localFileHandle)
  });

  loadCase(resumeIdx);
  setSaveStatusBadge("saved", localFileHandle ? `Resumed • ${localFileName}` : "Resumed • Server");
}

function notifyStage0ToolLocked(toolLabel) {
  if (currentStage !== 0 || !stageGuidanceText) return;
  logTelemetry("STAGE0_TOOL_LOCKED", { tool: toolLabel });
  stageGuidanceText.textContent = `Stage 0 (Solo): ${toolLabel} unlocks AFTER you confirm your unassisted initial diagnosis ([1]–[7], then [ENTER]).`;
  if (guidanceNoticeTimer) clearTimeout(guidanceNoticeTimer);
  guidanceNoticeTimer = setTimeout(() => {
    guidanceNoticeTimer = null;
    if (currentStage === 0 && stageGuidanceText) {
      stageGuidanceText.textContent = "Examine specimen & metadata. AI forecast is blocked. Select your unassisted initial diagnosis with [1]–[7], then press [ENTER] to confirm.";
    }
  }, 2600);
}

function notifyStage3Locked(actionLabel) {
  if (currentStage !== 3 || !stageGuidanceText) return;
  logTelemetry("STAGE3_ACTION_LOCKED", {
    action: actionLabel,
    committed: Boolean(caseState?.committed)
  });
  stageGuidanceText.textContent = caseState?.committed
    ? `Read-only case: ${actionLabel} locked after sign-off. Press [D] or [ENTER] to return forward.`
    : `Stage 3 (Locked): ${actionLabel} is disabled after sign-off. Press [ENTER] to proceed to the next case.`;
  if (guidanceNoticeTimer) clearTimeout(guidanceNoticeTimer);
  guidanceNoticeTimer = setTimeout(() => {
    guidanceNoticeTimer = null;
    if (currentStage === 3 && stageGuidanceText) {
      stageGuidanceText.textContent = getDefaultStage3GuidanceText();
    }
  }, 2600);
}

// --- HEATMAP OVERLAY LOGIC ---
function setHeatmapOpacity(val, skipUsedFlag = false, source = "slider") {
  if (!skipUsedFlag && (currentStage === 0 || currentStage === 3 || caseState?.isLocked)) return;
  const prevVal = heatmapOpacitySlider ? (parseInt(heatmapOpacitySlider.value, 10) || 0) : 0;
  const clamped = Math.max(0, Math.min(100, val));
  if (heatmapImageEl) heatmapImageEl.style.opacity = clamped / 100;
  if (heatmapOpacitySlider) heatmapOpacitySlider.value = clamped;
  if (opacityValEl) opacityValEl.textContent = `${clamped}%`;

  if (caseState) {
    caseState.savedHeatmapOpacity = clamped;
    caseState.heatmapMaxOpacity = Math.max(caseState.heatmapMaxOpacity || 0, clamped);
    if (clamped > 0 && !skipUsedFlag) {
      caseState.heatmapUsed = true;
    }

    if (!caseState.isLocked) {
      if (clamped > 0 && heatmapOpenTimestamp === null) {
        heatmapOpenTimestamp = Date.now();
      } else if (clamped === 0 && heatmapOpenTimestamp !== null) {
        caseState.dwellHeatmapMs = (caseState.dwellHeatmapMs || 0) + Math.max(0, Date.now() - heatmapOpenTimestamp);
        heatmapOpenTimestamp = null;
      }
    }
  }

  if (!skipUsedFlag && clamped !== prevVal) {
    logTelemetry("HEATMAP_OPACITY_CHANGED", {
      opacity: clamped,
      prev_opacity: prevVal,
      source
    });
    if (clamped > 0 && isTutorialCase1Active() && !tutorialProgress.heatmapInteracted) {
      tutorialProgress.heatmapInteracted = true;
      saveStateToLocalStorage();
      if (currentCoachStep === "stage1_heatmap") {
        syncTutorialCoachmark();
      }
    }
  }
}

function stepHeatmapOpacity(delta, source = "step") {
  if (currentStage === 0 || currentStage === 3 || caseState?.isLocked) return;
  if (!isHeatmapAllowed(currentCase)) return;
  const curr = parseInt(heatmapOpacitySlider.value, 10) || 0;
  setHeatmapOpacity(curr + delta, false, source);
}

// --- PRECEDENT TWINS TOGGLE ---
function toggleTwinsView(source = "toggle") {
  if (currentStage === 0 || currentStage === 3 || caseState?.isLocked) return;
  if (!isTwinsAllowed(currentCase)) return;
  const isHidden = leftPanelTwins.classList.contains("hidden");
  if (isHidden) {
    openTwinsView(source);
  } else {
    closeTwinsView({ source });
  }
}

function openTwinsView(source = "unknown") {
  if (currentStage === 0 || currentStage === 3 || caseState?.isLocked) return;
  if (!isTwinsAllowed(currentCase)) return;
  const wasHidden = leftPanelTwins ? leftPanelTwins.classList.contains("hidden") : true;
  if (leftPanelNormal) leftPanelNormal.classList.add("hidden");
  if (leftPanelTwins) leftPanelTwins.classList.remove("hidden");
  if (rightPanelNormal) rightPanelNormal.classList.add("hidden");
  if (rightPanelTwins) rightPanelTwins.classList.remove("hidden");

  if (wasHidden) {
    if (caseState) {
      caseState.twinsUsed = true;
      caseState.twinsOpenCount = (caseState.twinsOpenCount || 0) + 1;
    }
    twinOpenTimestamp = Date.now();
    logTelemetry("TWINS_OPENED", {
      source,
      mode: isCaseOod(currentCase) ? "nearest_latent" : "contrastive"
    });
    if (isTutorialCase1Active()) {
      tutorialProgress.heatmapCoachDone = true;
      tutorialProgress.twinsInteracted = true;
      saveStateToLocalStorage();
      syncTutorialCoachmark();
    }
  }
}

function closeTwinsView(opts = {}) {
  const silent = Boolean(opts.silent);
  const source = opts.source || "unknown";
  const wasOpen = leftPanelTwins && !leftPanelTwins.classList.contains("hidden");

  if (leftPanelNormal) leftPanelNormal.classList.remove("hidden");
  if (leftPanelTwins) leftPanelTwins.classList.add("hidden");
  if (rightPanelNormal) rightPanelNormal.classList.remove("hidden");
  if (rightPanelTwins) rightPanelTwins.classList.add("hidden");

  let durationMs = 0;
  if (twinOpenTimestamp && caseState && !caseState.isLocked) {
    durationMs = Math.max(0, Date.now() - twinOpenTimestamp);
    caseState.dwellTwinsMs = (caseState.dwellTwinsMs || 0) + durationMs;
    twinOpenTimestamp = null;
  } else if (twinOpenTimestamp) {
    twinOpenTimestamp = null;
  }

  if (!silent && wasOpen) {
    logTelemetry("TWINS_CLOSED", { source, duration_ms: durationMs });
    if (isTutorialCase1Active() && tutorialProgress.twinsInteracted) {
      tutorialProgress.twinsCoachDone = true;
      saveStateToLocalStorage();
      syncTutorialCoachmark();
    }
  }
}

function renderTwinsData(caseObj) {
  const leftTwinsTypePill = document.getElementById("leftTwinsTypePill");
  const leftTwinsCasesCount = document.getElementById("leftTwinsCasesCount");
  const leftTwinsKeyWrap = document.getElementById("leftTwinsKeyWrap");
  const leftTwinsKey = document.getElementById("leftTwinsKey");
  const leftTwinsLabel = document.getElementById("leftTwinsLabel");

  const rightTwinsTypePill = document.getElementById("rightTwinsTypePill");
  const rightTwinsCasesCount = document.getElementById("rightTwinsCasesCount");
  const rightTwinsKeyWrap = document.getElementById("rightTwinsKeyWrap");
  const rightTwinsKey = document.getElementById("rightTwinsKey");
  const rightTwinsLabel = document.getElementById("rightTwinsLabel");

  // Always clear stale DOM cards and column selection first
  currentLeftClass = null;
  currentRightClass = null;
  updateTwinsColumnHighlighting(null);
  if (leftTwinsCardsRow) leftTwinsCardsRow.innerHTML = "";
  if (rightTwinsCardsRow) rightTwinsCardsRow.innerHTML = "";

  const emptyFallbackHtml = (msg) =>
    `<div style="text-align: center; color: var(--text-muted); padding: 20px 10px; font-family: var(--font-mono); font-size: 11px;">${msg}</div>`;

  if (!caseObj || !isTwinsAllowed(caseObj)) {
    if (leftPanelTwins) leftPanelTwins.classList.remove("ood-nearest-mode");
    if (rightPanelTwins) rightPanelTwins.classList.remove("ood-nearest-mode");
    if (leftTwinsCasesCount) leftTwinsCasesCount.textContent = "Unavailable";
    if (rightTwinsCasesCount) rightTwinsCasesCount.textContent = "Unavailable";
    if (leftTwinsCardsRow) leftTwinsCardsRow.innerHTML = emptyFallbackHtml("Reference twins disabled for this case");
    if (rightTwinsCardsRow) rightTwinsCardsRow.innerHTML = emptyFallbackHtml("Reference twins disabled for this case");
    return;
  }

  const p = caseObj.precedents;
  const isOod = isCaseOod(caseObj) || p?.mode === "nearest_latent";

  if (!p) {
    if (leftPanelTwins) leftPanelTwins.classList.remove("ood-nearest-mode");
    if (rightPanelTwins) rightPanelTwins.classList.remove("ood-nearest-mode");
    if (leftTwinsCasesCount) leftTwinsCasesCount.textContent = "0 Twins";
    if (rightTwinsCasesCount) rightTwinsCasesCount.textContent = "0 Twins";
    if (leftTwinsCardsRow) leftTwinsCardsRow.innerHTML = emptyFallbackHtml("No reference twins available");
    if (rightTwinsCardsRow) rightTwinsCardsRow.innerHTML = emptyFallbackHtml("No reference twins available");
    return;
  }

  if (isOod) {
    // OOD mode: show purely morphological nearest_latent biopsy twins (no AI prediction)
    const nearestTwins = p.nearest_latent || [];
    const leftNearest = nearestTwins.slice(0, 3);
    const rightNearest = nearestTwins.slice(3, 6);

    if (leftPanelTwins) leftPanelTwins.classList.add("ood-nearest-mode");
    if (rightPanelTwins) rightPanelTwins.classList.add("ood-nearest-mode");

    if (leftTwinsTypePill) {
      leftTwinsTypePill.className = "twins-type-pill latent-match";
      leftTwinsTypePill.textContent = "Nearest Neighbor";
    }
    if (leftTwinsCasesCount) {
      leftTwinsCasesCount.textContent = leftNearest.length > 0 ? `Ranks #1–#${leftNearest.length}` : "0 Matches";
    }
    if (leftTwinsKeyWrap) leftTwinsKeyWrap.classList.add("hidden");
    if (leftTwinsLabel) leftTwinsLabel.textContent = "Morphological Neighbors";

    if (rightTwinsTypePill) {
      rightTwinsTypePill.className = "twins-type-pill latent-match";
      rightTwinsTypePill.textContent = "Nearest Neighbor";
    }
    if (rightTwinsCasesCount) {
      rightTwinsCasesCount.textContent = rightNearest.length > 0 ? `Ranks #4–#${3 + rightNearest.length}` : "0 Matches";
    }
    if (rightTwinsKeyWrap) rightTwinsKeyWrap.classList.add("hidden");
    if (rightTwinsLabel) rightTwinsLabel.textContent = "Manifold References (No AI)";

    function renderNearestCardList(twinsList, rankOffset) {
      if (!twinsList || twinsList.length === 0) {
        return emptyFallbackHtml("No nearest latent twins found");
      }
      return twinsList.map((twin, idx) => {
        const simText = typeof twin.similarity_pct === "number" ? twin.similarity_pct.toFixed(1) : Number(twin.similarity_pct || 0).toFixed(1);
        const distText = typeof twin.distance === "number" ? twin.distance.toFixed(3) : "--";
        return `
        <div class="twin-card-v2" title="Nearest Neighbor #${rankOffset + idx + 1}: ${twin.diagnosis} (${simText}% Cosine Similarity, dist=${distText})">
          <div class="twin-card-top-row">
            <span class="twin-case-num">Match #${rankOffset + idx + 1}</span>
            <span class="twin-sim-badge">${simText}% Cos. Sim.</span>
          </div>
          <div class="twin-img-container">
            <img src="${twin.image}" alt="Reference Specimen" loading="lazy" />
          </div>
          <div class="twin-bottom-row">
            <span class="twin-diag-name">${twin.diagnosis}</span>
          </div>
        </div>
      `;
      }).join("");
    }

    if (leftTwinsCardsRow) leftTwinsCardsRow.innerHTML = renderNearestCardList(leftNearest, 0);
    if (rightTwinsCardsRow) rightTwinsCardsRow.innerHTML = renderNearestCardList(rightNearest, 3);
    return;
  }

  // Standard In-Distribution mode: Contrastive Top AI Match vs Rival AI Match
  if (leftPanelTwins) leftPanelTwins.classList.remove("ood-nearest-mode");
  if (rightPanelTwins) rightPanelTwins.classList.remove("ood-nearest-mode");
  if (leftTwinsKeyWrap) leftTwinsKeyWrap.classList.remove("hidden");
  if (rightTwinsKeyWrap) rightTwinsKeyWrap.classList.remove("hidden");

  const predTwins = p.contrastive?.predicted_twins || (p.top_match ? [p.top_match] : []);
  const rivalTwins = p.contrastive?.rival_twins || (p.rival_match ? [p.rival_match] : []);

  currentLeftClass = caseObj.ai_assessment?.predicted_class?.short_name || (predTwins[0] ? predTwins[0].dx_short : null);
  currentRightClass = p.rival_match?.dx_short || caseObj.ai_assessment?.rival_class || (rivalTwins[0] ? rivalTwins[0].dx_short : null);

  const predObj = DIAG_CLASSES.find(d => d.id === currentLeftClass);
  const rivalObj = DIAG_CLASSES.find(d => d.id === currentRightClass);

  if (leftTwinsTypePill) {
    leftTwinsTypePill.className = "twins-type-pill top-match";
    leftTwinsTypePill.textContent = "Top AI Match";
  }
  if (leftTwinsCasesCount) leftTwinsCasesCount.textContent = `${predTwins.length} Confirmed Twins`;
  if (leftTwinsKey) leftTwinsKey.textContent = predObj ? predObj.key : "1";
  if (leftTwinsLabel) leftTwinsLabel.textContent = predObj ? predObj.name : "Top AI Match";

  if (rightTwinsTypePill) {
    rightTwinsTypePill.className = "twins-type-pill rival-match";
    rightTwinsTypePill.textContent = "Rival AI Match";
  }
  if (rightTwinsCasesCount) rightTwinsCasesCount.textContent = `${rivalTwins.length} Confirmed Twins`;
  if (rightTwinsKey) rightTwinsKey.textContent = rivalObj ? rivalObj.key : "2";
  if (rightTwinsLabel) rightTwinsLabel.textContent = rivalObj ? rivalObj.name : "Rival Match";

  function renderCardList(twinsList) {
    if (!twinsList || twinsList.length === 0) {
      return emptyFallbackHtml("No reference twins found");
    }
    return twinsList.map((twin, idx) => {
      const simText = typeof twin.similarity_pct === "number" ? twin.similarity_pct.toFixed(1) : Number(twin.similarity_pct || 0).toFixed(1);
      const distText = typeof twin.distance === "number" ? twin.distance.toFixed(3) : "--";
      return `
      <div class="twin-card-v2" title="Precedent Twin #${idx + 1} (${simText}% Cosine Similarity, dist=${distText})">
        <div class="twin-card-top-row">
          <span class="twin-case-num">Case #${idx + 1}</span>
          <span class="twin-sim-badge">${simText}% Cos. Sim.</span>
        </div>
        <div class="twin-img-container">
          <img src="${twin.image}" alt="Reference Specimen" loading="lazy" />
        </div>
      </div>
    `;
    }).join("");
  }

  if (leftTwinsCardsRow) leftTwinsCardsRow.innerHTML = renderCardList(predTwins);
  if (rightTwinsCardsRow) rightTwinsCardsRow.innerHTML = renderCardList(rivalTwins);

  const activeDx = caseState ? (caseState.finalDiagnosis || caseState.initialDiagnosis) : null;
  updateTwinsColumnHighlighting(activeDx);
}

// --- LIVE DWELL TIMER ---
function startDwellTimer() {
  stopDwellTimer();
  if (!caseState) return;
  if (dwellTimerBadge) {
    dwellTimerBadge.textContent = `${((caseState.activeElapsedMs || 0) / 1000).toFixed(1)}s`;
  }
  dwellTimerInterval = setInterval(() => {
    if (!caseState || caseState.isLocked) return;
    caseState.activeElapsedMs = (caseState.activeElapsedMs || 0) + 100;
    const elapsedSec = (caseState.activeElapsedMs / 1000).toFixed(1);
    if (dwellTimerBadge) dwellTimerBadge.textContent = `${elapsedSec}s`;
  }, 100);
}

function stopDwellTimer() {
  if (dwellTimerInterval) {
    clearInterval(dwellTimerInterval);
    dwellTimerInterval = null;
  }
}
