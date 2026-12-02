/**
 * Real-time Telemetry Client for AI & Computer Vision Fitness Trainer.
 * Connects via WebSocket (`/ws/telemetry`) with automatic Server-Sent Events (`/events`) fallback.
 */

(() => {
  const MUSCLE_ORDER = [
    "Quadriceps",
    "Glutes",
    "Core",
    "Chest",
    "Triceps",
    "Biceps",
    "Shoulders",
    "Lower Back",
  ];

  // Expected prime movers vs compensatory muscles per exercise for biomechanical color cues
  const PRIME_MOVERS = {
    Squat: new Set(["Quadriceps", "Glutes", "Core"]),
    "Push-up": new Set(["Chest", "Triceps", "Shoulders", "Core"]),
    "Bicep Curl": new Set(["Biceps", "Core"]),
    "Shoulder Press": new Set(["Shoulders", "Triceps", "Core"]),
    "Chest Press": new Set(["Chest", "Triceps", "Shoulders"]),
    Relaxed: new Set(),
  };

  const COMPENSATORY_MUSCLES = {
    Squat: new Set(["Lower Back"]),
    "Push-up": new Set(["Lower Back"]),
    "Bicep Curl": new Set(["Shoulders", "Lower Back"]),
    "Shoulder Press": new Set(["Lower Back"]),
    "Chest Press": new Set(["Lower Back"]),
    Relaxed: new Set(),
  };

  const EXERCISE_TABLE_ORDER = [
    "Squat",
    "Push-up",
    "Bicep Curl",
    "Shoulder Press",
    "Chest Press",
  ];

  const dom = {
    statusDot: document.getElementById("status-dot"),
    streamMeta: document.getElementById("stream-meta-text"),
    videoPanelTitle: document.getElementById("video-panel-title"),
    fpsReadout: document.getElementById("camera-fps-readout"),
    streamsGrid: document.getElementById("video-streams-grid"),
    frontFeed: document.getElementById("live-video-feed"),
    sideFeed: document.getElementById("side-video-feed"),
    frontPoseDot: document.getElementById("front-pose-dot"),
    sidePoseDot: document.getElementById("side-pose-dot"),
    skeletonViewMeta: document.getElementById("skeleton-view-meta"),
    liveSkeletonCanvas: document.getElementById("live-skeleton-canvas"),
    optimalSkeletonCanvas: document.getElementById("optimal-skeleton-canvas"),
    similarityValue: document.getElementById("similarity-rate-value"),
    similarityBadge: document.getElementById("similarity-status-badge"),
    similarityBar: document.getElementById("similarity-progress-bar"),
    similarityFill: document.getElementById("similarity-progress-fill"),
    exerciseVal: document.getElementById("detected-exercise"),
    exerciseIcon: document.getElementById("detected-exercise-icon"),
    postureTag: document.getElementById("posture-regime-tag"),
    confidenceVal: document.getElementById("classifier-confidence"),
    confidenceBadge: document.getElementById("confidence-status-badge"),
    confidenceBar: document.getElementById("confidence-progress-bar"),
    confidenceFill: document.getElementById("confidence-progress-fill"),
    repCount: document.getElementById("rep-count"),
    repStage: document.getElementById("rep-stage"),
    formValue: document.getElementById("form-accuracy-value"),
    formBadge: document.getElementById("form-quality-badge"),
    formBar: document.getElementById("form-progress-bar"),
    formFill: document.getElementById("form-progress-fill"),
    muscleContainer: document.getElementById("muscle-bars-container"),
    sessionGrandTotal: document.getElementById("session-grand-total"),
    sessionTotalsTbody: document.getElementById("session-totals-tbody"),
    formCueToast: document.getElementById("form-cue-toast"),
    formCueText: document.getElementById("form-cue-text"),
    formCueLink: document.getElementById("form-cue-link"),
  };

  const muscleRows = new Map();
  const sessionRows = new Map();
  const prevSessionTotals = {};
  let lastRepCount = 0;
  let sideStreamMounted = false;
  let sideDisconnectTimer = null;
  let frontRetryTimer = null;
  let sideRetryTimer = null;
  let hasDisconnectedOnce = false;
  let isSocketConnected = false;
  const SIDE_DISCONNECT_GRACE_MS = 1800;

  // Periodic slide-left / slide-right viewpoint cycling for the pure-black skeleton canvases
  const SKELETON_SLIDE_INTERVAL_MS = 6000;
  let skeletonViewIdx = 0;
  let lastSkeletonViewKey = null;
  let lastSkeletonSlideAt = Date.now();
  let skeletonSlideDir = "right";

  // Anti-spam top coaching notification: slides in for 3.6s, slides out, then waits 8 full seconds
  const FORM_CUE_COOLDOWN_AFTER_HIDE_MS = 8000;
  const FORM_CUE_VISIBLE_MS = 3600;
  const FORM_CUE_ONSET_MS = 1400;
  let isFormCueVisible = false;
  let isFormCueHovered = false;
  let nextFormCueAllowedAt = 0;
  let activeExerciseSince = null;
  let formCueHideTimer = null;

  function scheduleFormCueHide(delayMs) {
    if (formCueHideTimer !== null) {
      clearTimeout(formCueHideTimer);
    }
    formCueHideTimer = setTimeout(() => {
      formCueHideTimer = null;
      if (isFormCueHovered) return;
      isFormCueVisible = false;
      nextFormCueAllowedAt = Date.now() + FORM_CUE_COOLDOWN_AFTER_HIDE_MS;
      if (dom.formCueToast) {
        dom.formCueToast.classList.remove("is-visible");
      }
    }, delayMs);
  }

  if (dom.formCueToast) {
    dom.formCueToast.addEventListener("mouseenter", () => {
      isFormCueHovered = true;
      if (formCueHideTimer !== null) {
        clearTimeout(formCueHideTimer);
        formCueHideTimer = null;
      }
    });
    dom.formCueToast.addEventListener("mouseleave", () => {
      isFormCueHovered = false;
      if (isFormCueVisible) {
        scheduleFormCueHide(1500);
      }
    });
  }

  function hideFormCueToast() {
    if (formCueHideTimer !== null) {
      clearTimeout(formCueHideTimer);
      formCueHideTimer = null;
    }
    if (isFormCueVisible) {
      isFormCueVisible = false;
      nextFormCueAllowedAt = Date.now() + FORM_CUE_COOLDOWN_AFTER_HIDE_MS;
    }
    if (dom.formCueToast) {
      dom.formCueToast.classList.remove("is-visible");
    }
  }

  function handleFormCueToast(cue, isRelaxed) {
    if (!dom.formCueToast || !dom.formCueText) return;
    if (isRelaxed || !cue || !cue.text) {
      activeExerciseSince = null;
      if (isFormCueVisible && !isFormCueHovered) {
        hideFormCueToast();
      }
      return;
    }

    // Never overwrite or re-trigger while a notification is already on screen
    if (isFormCueVisible) {
      return;
    }

    const nowMs = Date.now();
    if (activeExerciseSince === null) {
      activeExerciseSince = nowMs;
      return;
    }
    if (nowMs - activeExerciseSince < FORM_CUE_ONSET_MS) {
      return;
    }
    if (nowMs < nextFormCueAllowedAt) {
      return;
    }

    isFormCueVisible = true;
    dom.formCueText.textContent = cue.text;
    if (dom.formCueLink) {
      if (cue.youtube_url) {
        dom.formCueLink.href = cue.youtube_url;
        dom.formCueLink.classList.remove("is-hidden");
      } else {
        dom.formCueLink.href = "#";
        dom.formCueLink.classList.add("is-hidden");
      }
    }
    dom.formCueToast.classList.remove("tone-optimal", "tone-warning", "tone-strain");
    const tone = cue.tone === "strain" ? "tone-strain" : cue.tone === "warning" ? "tone-warning" : "tone-optimal";
    dom.formCueToast.classList.add(tone, "is-visible");

    scheduleFormCueHide(FORM_CUE_VISIBLE_MS);
  }

  function triggerSkeletonSlide(direction) {
    const cls = direction === "left" ? "slide-from-left" : "slide-from-right";
    for (const canvas of [dom.liveSkeletonCanvas, dom.optimalSkeletonCanvas]) {
      if (!canvas) continue;
      canvas.classList.remove("slide-from-right", "slide-from-left");
      // Force reflow so the CSS slide keyframe replays cleanly
      void canvas.offsetWidth;
      canvas.classList.add(cls);
    }
  }

  function refreshFrontStream() {
    if (!dom.frontFeed) return;
    dom.frontFeed.src = `/video_feed?t=${Date.now()}`;
  }

  if (dom.frontFeed) {
    dom.frontFeed.addEventListener("error", () => {
      if (frontRetryTimer !== null) return;
      frontRetryTimer = setTimeout(() => {
        frontRetryTimer = null;
        refreshFrontStream();
      }, 900);
    });
  }

  if (dom.sideFeed) {
    dom.sideFeed.addEventListener("error", () => {
      if (!sideStreamMounted || sideRetryTimer !== null) return;
      sideRetryTimer = setTimeout(() => {
        sideRetryTimer = null;
        if (sideStreamMounted && dom.sideFeed) {
          dom.sideFeed.src = `/video_feed_side?t=${Date.now()}`;
        }
      }, 900);
    });
  }

  const SKELETON_EDGES = [
    // Head-to-shoulders
    [0, 11],
    [0, 12],
    // Torso
    [11, 12],
    [11, 23],
    [12, 24],
    [23, 24],
    // Left arm
    [11, 13],
    [13, 15],
    // Right arm
    [12, 14],
    [14, 16],
    // Left leg & foot
    [23, 25],
    [25, 27],
    [27, 31],
    // Right leg & foot
    [24, 26],
    [26, 28],
    [28, 32],
  ];

  const TORSO_SET = new Set([11, 12, 23, 24]);

  function drawPureSkeleton(canvas, joints, palette) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.round(rect.width));
    const cssH = Math.max(1, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);

    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Pure black background (zero overlays or clutter)
    ctx.fillStyle = "#05070a";
    ctx.fillRect(0, 0, cssW, cssH);

    if (!joints || Object.keys(joints).length < 4) {
      ctx.restore();
      return;
    }

    // Preserve 1:1 square aspect ratio centered inside the black canvas
    const boxSize = Math.min(cssW, cssH) * 0.92;
    const offX = (cssW - boxSize) * 0.5;
    const offY = (cssH - boxSize) * 0.5;

    const toPx = (pt) => [offX + pt[0] * boxSize, offY + pt[1] * boxSize];

    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // 1. Draw glowing anatomical skeleton limbs
    for (const [a, b] of SKELETON_EDGES) {
      const pa = joints[String(a)];
      const pb = joints[String(b)];
      if (!pa || !pb) continue;
      if (pa[2] < 0.32 || pb[2] < 0.32) continue;

      const [x1, y1] = toPx(pa);
      const [x2, y2] = toPx(pb);
      const isTorso = TORSO_SET.has(a) && TORSO_SET.has(b);

      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = isTorso ? palette.torso : palette.limb;
      ctx.lineWidth = isTorso ? 3.2 : 2.8;
      ctx.shadowColor = palette.glow;
      ctx.shadowBlur = 7;
      ctx.stroke();
    }

    // 2. Draw crisp joint dots
    ctx.shadowBlur = 5;
    for (const key of Object.keys(joints)) {
      const pt = joints[key];
      if (!pt || pt[2] < 0.32) continue;
      const [jx, jy] = toPx(pt);
      const idx = Number(key);
      const isHead = idx === 0;
      const radius = isHead ? 5.5 : 3.6;

      ctx.beginPath();
      ctx.arc(jx, jy, radius, 0, Math.PI * 2);
      ctx.fillStyle = isHead ? palette.limb : "#ffffff";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(jx, jy, radius + 1.1, 0, Math.PI * 2);
      ctx.strokeStyle = palette.limb;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    ctx.restore();
  }

  function applySimilarityTone(score, active) {
    if (!dom.similarityValue || !dom.similarityFill) return;
    if (dom.similarityBadge) {
      dom.similarityBadge.classList.remove("tone-optimal", "tone-warning", "tone-strain");
    }

    if (!active || score === null || score === undefined) {
      dom.similarityValue.textContent = "N/A";
      dom.similarityFill.style.width = "0%";
      dom.similarityFill.style.backgroundColor = "var(--tone-idle)";
      if (dom.similarityBar) dom.similarityBar.setAttribute("aria-valuenow", "0");
      if (dom.similarityBadge) dom.similarityBadge.textContent = "Waiting";
      return;
    }

    const clamped = Math.max(0, Math.min(100, Number(score)));
    const rounded = Math.round(clamped);
    dom.similarityValue.textContent = `${rounded}%`;
    dom.similarityFill.style.width = `${clamped.toFixed(1)}%`;
    if (dom.similarityBar) dom.similarityBar.setAttribute("aria-valuenow", String(rounded));

    if (rounded >= 82) {
      if (dom.similarityBadge) {
        dom.similarityBadge.textContent = "High Match";
        dom.similarityBadge.classList.add("tone-optimal");
      }
      dom.similarityFill.style.backgroundColor = "var(--tone-optimal)";
    } else if (rounded >= 62) {
      if (dom.similarityBadge) {
        dom.similarityBadge.textContent = "Moderate Match";
        dom.similarityBadge.classList.add("tone-warning");
      }
      dom.similarityFill.style.backgroundColor = "var(--tone-warning)";
    } else {
      if (dom.similarityBadge) {
        dom.similarityBadge.textContent = "Form Divergence";
        dom.similarityBadge.classList.add("tone-strain");
      }
      dom.similarityFill.style.backgroundColor = "var(--tone-strain)";
    }
  }

  function initMuscleChart() {
    const frag = document.createDocumentFragment();
    for (const name of MUSCLE_ORDER) {
      const idSlug = name.toLowerCase().replace(/\s+/g, "-");
      const row = document.createElement("div");
      row.className = "muscle-row";
      row.id = `muscle-row-${idSlug}`;

      const labelGroup = document.createElement("div");
      labelGroup.className = "muscle-label-group";

      const icon = document.createElement("img");
      icon.className = "muscle-icon";
      icon.src = `/static/icons/muscles/${idSlug}.png`;
      icon.alt = `${name} anatomical icon`;
      icon.width = 28;
      icon.height = 28;

      const label = document.createElement("span");
      label.className = "muscle-name";
      label.textContent = name;

      labelGroup.appendChild(icon);
      labelGroup.appendChild(label);

      const track = document.createElement("div");
      track.className = "muscle-bar-track";

      const fill = document.createElement("div");
      fill.className = "muscle-bar-fill is-idle";
      fill.id = `muscle-fill-${idSlug}`;
      track.appendChild(fill);

      const pct = document.createElement("span");
      pct.className = "muscle-pct";
      pct.id = `muscle-pct-${idSlug}`;
      pct.textContent = "0%";

      row.appendChild(labelGroup);
      row.appendChild(track);
      row.appendChild(pct);
      frag.appendChild(row);

      muscleRows.set(name, { row, fill, pct });
    }
    dom.muscleContainer.appendChild(frag);
  }

  const EXERCISE_ICON_SLUGS = {
    Relaxed: "relaxed",
    Squat: "squat",
    "Push-up": "push-up",
    "Bicep Curl": "bicep-curl",
    "Shoulder Press": "shoulder-press",
    "Chest Press": "chest-press",
  };
  let lastExerciseIconSlug = "relaxed";

  function initSessionTable() {
    if (!dom.sessionTotalsTbody) return;
    const frag = document.createDocumentFragment();
    for (const name of EXERCISE_TABLE_ORDER) {
      const slug = EXERCISE_ICON_SLUGS[name] || name.toLowerCase().replace(/\s+/g, "-");
      const tr = document.createElement("tr");
      tr.id = `session-row-${slug}`;

      const tdName = document.createElement("td");
      const nameWrap = document.createElement("div");
      nameWrap.className = "session-ex-cell";

      const exIcon = document.createElement("img");
      exIcon.className = "session-ex-icon";
      exIcon.src = `/static/icons/exercises/${slug}.png`;
      exIcon.alt = `${name} icon`;
      exIcon.width = 24;
      exIcon.height = 24;

      const exText = document.createElement("span");
      exText.textContent = name;

      nameWrap.appendChild(exIcon);
      nameWrap.appendChild(exText);
      tdName.appendChild(nameWrap);

      const tdSets = document.createElement("td");
      tdSets.className = "num-col";
      tdSets.textContent = "0";

      const tdReps = document.createElement("td");
      tdReps.className = "num-col total-reps-cell";
      tdReps.textContent = "0";

      tr.appendChild(tdName);
      tr.appendChild(tdSets);
      tr.appendChild(tdReps);
      frag.appendChild(tr);

      sessionRows.set(name, { tr, tdSets, tdReps });
      prevSessionTotals[name] = 0;
    }
    dom.sessionTotalsTbody.appendChild(frag);
  }

  function updateSessionTable(sessionTotals, sessionSets, currentExercise) {
    if (!dom.sessionTotalsTbody) return;
    const totals = sessionTotals || {};
    const sets = sessionSets || {};
    let grandTotal = 0;

    for (const name of EXERCISE_TABLE_ORDER) {
      const entry = sessionRows.get(name);
      if (!entry) continue;
      const totalVal = Math.max(0, Math.round(Number(totals[name] ?? 0)));
      const setsVal = Math.max(0, Math.round(Number(sets[name] ?? 0)));
      grandTotal += totalVal;

      entry.tdSets.textContent = String(setsVal);
      entry.tdReps.textContent = String(totalVal);
      entry.tr.classList.toggle("is-current-ex", name === currentExercise);
      entry.tr.classList.toggle("has-reps", totalVal > 0);

      if (totalVal > (prevSessionTotals[name] || 0)) {
        entry.tr.classList.add("row-flash");
        setTimeout(() => entry.tr.classList.remove("row-flash"), 900);
      }
      prevSessionTotals[name] = totalVal;
    }

    if (dom.sessionGrandTotal) {
      dom.sessionGrandTotal.textContent = `${grandTotal} ${grandTotal === 1 ? "Rep" : "Reps"}`;
    }
  }

  function applyConfidenceTone(confPct) {
    if (!dom.confidenceVal || !dom.confidenceFill) return;
    const clamped = Math.max(0, Math.min(100, Math.round(confPct)));
    dom.confidenceVal.textContent = `${clamped}%`;
    dom.confidenceFill.style.width = `${clamped}%`;
    if (dom.confidenceBar) {
      dom.confidenceBar.setAttribute("aria-valuenow", String(clamped));
    }
    if (dom.confidenceBadge) {
      dom.confidenceBadge.classList.remove("tone-optimal", "tone-warning", "tone-strain");
      if (clamped >= 80) {
        dom.confidenceBadge.textContent = "High Certainty";
        dom.confidenceBadge.classList.add("tone-optimal");
        dom.confidenceFill.style.backgroundColor = "var(--tone-optimal)";
      } else if (clamped >= 55) {
        dom.confidenceBadge.textContent = "Moderate Certainty";
        dom.confidenceBadge.classList.add("tone-warning");
        dom.confidenceFill.style.backgroundColor = "var(--tone-warning)";
      } else {
        dom.confidenceBadge.textContent = "Low Certainty";
        dom.confidenceBadge.classList.add("tone-strain");
        dom.confidenceFill.style.backgroundColor = "var(--tone-strain)";
      }
    }
  }

  function applyFormTone(score, isRelaxed) {
    dom.formBadge.classList.remove("tone-optimal", "tone-warning", "tone-strain");

    if (isRelaxed || score === null || score === undefined) {
      dom.formValue.textContent = "N/A";
      dom.formBadge.textContent = "Idle State";
      dom.formFill.style.width = "0%";
      dom.formFill.style.backgroundColor = "var(--tone-idle)";
      dom.formBar.setAttribute("aria-valuenow", "0");
      return;
    }

    const clamped = Math.max(0, Math.min(100, Number(score)));
    dom.formValue.textContent = `${Math.round(clamped)}%`;
    dom.formFill.style.width = `${clamped.toFixed(1)}%`;
    dom.formBar.setAttribute("aria-valuenow", String(Math.round(clamped)));

    if (clamped >= 80) {
      dom.formBadge.textContent = "Optimal Biomechanics";
      dom.formBadge.classList.add("tone-optimal");
      dom.formFill.style.backgroundColor = "var(--tone-optimal)";
    } else if (clamped >= 58) {
      dom.formBadge.textContent = "Moderate Deviation";
      dom.formBadge.classList.add("tone-warning");
      dom.formFill.style.backgroundColor = "var(--tone-warning)";
    } else {
      dom.formBadge.textContent = "Form Compensation";
      dom.formBadge.classList.add("tone-strain");
      dom.formFill.style.backgroundColor = "var(--tone-strain)";
    }
  }

  function renderTelemetry(data) {
    if (!data || !data.exercise) return;

    const exercise = data.exercise;
    const isRelaxed = Boolean(data.is_relaxed || exercise === "Relaxed");

    // 1. Detected Exercise / State + Exercise Icon + Posture Category Tag
    dom.exerciseVal.textContent = exercise;
    dom.exerciseVal.classList.toggle("is-relaxed", isRelaxed);
    if (dom.exerciseIcon) {
      const iconSlug = EXERCISE_ICON_SLUGS[exercise] || "relaxed";
      if (iconSlug !== lastExerciseIconSlug) {
        dom.exerciseIcon.src = `/static/icons/exercises/${iconSlug}.png`;
        dom.exerciseIcon.alt = `${exercise} icon`;
        lastExerciseIconSlug = iconSlug;
      }
      dom.exerciseIcon.classList.toggle("is-relaxed", isRelaxed);
    }
    if (dom.postureTag) {
      const reg = data.posture_regime;
      dom.postureTag.textContent =
        reg === "horizontal"
          ? "Lying"
          : reg === "standing"
            ? "Standing"
            : reg === "transition"
              ? "Transition"
              : "Standby";
    }

    // 2. AI Confidence Card (%)
    const confPct = Math.round((Number(data.confidence) || 0) * 100);
    applyConfidenceTone(confPct);

    // 2. Repetition Count + subtle micro-pulse on newly completed rep
    const reps = Number(data.reps ?? 0);
    if (reps > lastRepCount) {
      dom.repCount.classList.add("rep-pulse");
      setTimeout(() => dom.repCount.classList.remove("rep-pulse"), 180);
    }
    lastRepCount = reps;
    dom.repCount.textContent = String(reps);
    dom.repStage.textContent = data.rep_stage || (isRelaxed ? "IDLE" : "START");

    // 3. Form Accuracy (%)
    const formScore = isRelaxed ? null : data.form_accuracy;
    applyFormTone(formScore, isRelaxed);

    // 4. Target Muscle Load Horizontal Bars
    const loads = data.muscle_load || {};
    const primes = PRIME_MOVERS[exercise] || PRIME_MOVERS.Relaxed;
    const comps = COMPENSATORY_MUSCLES[exercise] || COMPENSATORY_MUSCLES.Relaxed;
    const numericForm = Number(data.form_accuracy_numeric ?? 100);

    for (const name of MUSCLE_ORDER) {
      const entry = muscleRows.get(name);
      if (!entry) continue;
      const val = Math.max(0, Math.min(100, Number(loads[name] ?? 0)));
      const rounded = Math.round(val);

      entry.fill.style.width = `${val.toFixed(1)}%`;
      entry.pct.textContent = `${rounded}%`;
      entry.row.classList.toggle("is-active", !isRelaxed && val >= 22);

      entry.fill.classList.remove("is-idle", "is-secondary", "is-compensatory");
      if (isRelaxed || val < 8) {
        entry.fill.classList.add("is-idle");
      } else if (comps.has(name) && numericForm < 78 && val >= 28) {
        entry.fill.classList.add("is-compensatory");
      } else if (!primes.has(name)) {
        entry.fill.classList.add("is-secondary");
      }
    }

    // 5. Live vs. Optimal Skeleton Canvases (auto-sliding viewpoints every 6s) + Similarity Rate
    const skel = data.skeleton_comparison || {};
    const skelActive = Boolean(skel.active);
    const availViews = skel.views && typeof skel.views === "object" ? skel.views : {};
    const viewKeys = ["side", "front", "angled"].filter(
      (k) => availViews[k] && availViews[k].live_joints && Object.keys(availViews[k].live_joints).length >= 4
    );

    let chosenLiveJoints = skelActive ? skel.live_joints : null;
    let chosenOptJoints = skelActive ? skel.optimal_joints : null;
    let chosenViewLabel = skel.view === "side" ? "Side View" : "Front View";

    if (skelActive && viewKeys.length > 0) {
      const nowMs = Date.now();
      if (viewKeys.length > 1 && nowMs - lastSkeletonSlideAt >= SKELETON_SLIDE_INTERVAL_MS) {
        skeletonViewIdx = (skeletonViewIdx + 1) % viewKeys.length;
        lastSkeletonSlideAt = nowMs;
        skeletonSlideDir = skeletonSlideDir === "right" ? "left" : "right";
      }
      if (skeletonViewIdx >= viewKeys.length) {
        skeletonViewIdx = 0;
      }
      const activeKey = viewKeys[skeletonViewIdx];
      if (lastSkeletonViewKey !== null && lastSkeletonViewKey !== activeKey) {
        triggerSkeletonSlide(skeletonSlideDir);
      }
      lastSkeletonViewKey = activeKey;

      const viewEntry = availViews[activeKey];
      chosenLiveJoints = viewEntry.live_joints;
      chosenOptJoints = viewEntry.optimal_joints;
      chosenViewLabel = viewEntry.label || chosenViewLabel;
    } else {
      lastSkeletonViewKey = null;
    }

    if (dom.skeletonViewMeta) {
      if (!skelActive) {
        dom.skeletonViewMeta.textContent = "Standby";
      } else {
        dom.skeletonViewMeta.textContent = `${exercise} · ${chosenViewLabel}`;
      }
    }
    drawPureSkeleton(dom.liveSkeletonCanvas, chosenLiveJoints, {
      limb: "#22d3ee",
      torso: "#e0f7ff",
      glow: "rgba(34, 211, 238, 0.45)",
    });
    drawPureSkeleton(dom.optimalSkeletonCanvas, chosenOptJoints, {
      limb: "#34d399",
      torso: "#d1fae5",
      glow: "rgba(52, 211, 153, 0.45)",
    });
    applySimilarityTone(skel.similarity_rate, skelActive);

    // 6. Completed Exercises Summary Table (updated when each set finishes)
    updateSessionTable(data.session_totals, data.session_sets, isRelaxed ? null : exercise);

    // 7. Periodic Top Slide-In / Slide-Out Live Form Coaching Notification (once per 6s)
    handleFormCueToast(data.form_cue, isRelaxed);

    // Dual-camera vs single-camera clean left-column layout sync (sticky while connected, debounced on disconnect)
    const cams = data.cameras || {};
    const frontCam = cams.front || {};
    const sideCam = cams.side || {};
    const sideReportedConnected = Boolean(sideCam.connected);

    if (sideReportedConnected) {
      if (sideDisconnectTimer !== null) {
        clearTimeout(sideDisconnectTimer);
        sideDisconnectTimer = null;
      }
      if (!sideStreamMounted) {
        sideStreamMounted = true;
        if (dom.streamsGrid) {
          dom.streamsGrid.classList.add("is-dual");
        }
        if (dom.sideFeed) {
          dom.sideFeed.src = `/video_feed_side?t=${Date.now()}`;
        }
      }
    } else if (sideStreamMounted && sideDisconnectTimer === null) {
      // Only collapse the Side View pane if the phone remains genuinely disconnected
      sideDisconnectTimer = setTimeout(() => {
        sideDisconnectTimer = null;
        sideStreamMounted = false;
        if (sideRetryTimer !== null) {
          clearTimeout(sideRetryTimer);
          sideRetryTimer = null;
        }
        if (dom.streamsGrid) {
          dom.streamsGrid.classList.remove("is-dual");
        }
        if (dom.sideFeed) {
          dom.sideFeed.removeAttribute("src");
        }
        if (dom.videoPanelTitle) {
          dom.videoPanelTitle.textContent = "Live Pose & Joint Index Stream";
        }
        if (isSocketConnected) {
          dom.streamMeta.textContent = "CV + ML TELEMETRY LIVE";
        }
      }, SIDE_DISCONNECT_GRACE_MS);
    }

    const isDual = sideStreamMounted;

    if (dom.frontPoseDot) {
      dom.frontPoseDot.classList.toggle("is-tracking", Boolean(frontCam.pose_detected));
    }
    if (dom.sidePoseDot) {
      dom.sidePoseDot.classList.toggle("is-tracking", Boolean(sideCam.pose_detected));
    }

    if (dom.videoPanelTitle) {
      dom.videoPanelTitle.textContent = isDual
        ? "Dual-View Pose & Joint Index Fusion"
        : "Live Pose & Joint Index Stream";
    }

    // Stream metadata
    const frontFpsVal = frontCam.fps ?? data.fps;
    const frontFps = frontFpsVal ? `${Number(frontFpsVal).toFixed(0)} FPS` : "-- FPS";
    if (isDual) {
      const sideFps = sideCam.fps ? `${Number(sideCam.fps).toFixed(0)} FPS` : "-- FPS";
      dom.fpsReadout.textContent = `Front ${frontFps} · Side ${sideFps}`;
      if (isSocketConnected) {
        dom.streamMeta.textContent = "DUAL-VIEW CV + AI FUSION LIVE";
      }
    } else {
      const modeLabel =
        data.source_mode === "webcam"
          ? "Front Webcam"
          : data.source_mode === "video_file"
            ? "Video Stream"
            : "MediaPipe Pose Studio";
      dom.fpsReadout.textContent = `${modeLabel} · ${frontFps}`;
      if (isSocketConnected) {
        dom.streamMeta.textContent = "CV + ML TELEMETRY LIVE";
      }
    }
  }

  function setConnected(connected) {
    if (connected && hasDisconnectedOnce) {
      // Server restarted while browser tab stayed open -> auto-refresh both live MJPEG feeds
      refreshFrontStream();
      if (sideStreamMounted && dom.sideFeed) {
        dom.sideFeed.src = `/video_feed_side?t=${Date.now()}`;
      }
    }
    if (!connected) {
      hasDisconnectedOnce = true;
    }
    isSocketConnected = connected;
    dom.statusDot.classList.toggle("disconnected", !connected);
    dom.streamMeta.textContent = connected
      ? sideStreamMounted
        ? "DUAL-VIEW CV + AI FUSION LIVE"
        : "CV + ML TELEMETRY LIVE"
      : "RECONNECTING STREAM...";
  }

  function startSSEFallback() {
    const evtSource = new EventSource("/events");
    evtSource.onopen = () => setConnected(true);
    evtSource.onmessage = (evt) => {
      try {
        renderTelemetry(JSON.parse(evt.data));
      } catch (_err) {
        // Ignore malformed frame
      }
    };
    evtSource.onerror = () => {
      setConnected(false);
    };
  }

  function connectTelemetry() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/telemetry`;
    let openedOnce = false;

    try {
      const ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        openedOnce = true;
        setConnected(true);
      };
      ws.onmessage = (event) => {
        try {
          renderTelemetry(JSON.parse(event.data));
        } catch (_err) {
          // Ignore malformed payload
        }
      };
      ws.onclose = () => {
        setConnected(false);
        if (openedOnce) {
          setTimeout(connectTelemetry, 1200);
        } else {
          startSSEFallback();
        }
      };
      ws.onerror = () => {
        ws.close();
      };
    } catch (_err) {
      startSSEFallback();
    }
  }

  function runCircularIrisIntro() {
    const stage = document.getElementById("intro-stage");
    const splash = document.getElementById("intro-splash");
    const openCircle = document.getElementById("iris-open-circle");
    if (!stage || !splash || !openCircle) return;

    const easeInOutCubic = (t) =>
      t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

    const getMaxRadiusPx = () => Math.ceil(Math.hypot(window.innerWidth, window.innerHeight) * 0.56);

    const HOLD_MS = 1850;
    const CLOSE_MS = 720;
    const PAUSE_CLOSED_MS = 140;
    const OPEN_MS = 780;

    // Set initial full-bleed circle on splash
    const initR = getMaxRadiusPx();
    splash.style.clipPath = `circle(${initR}px at 50% 50%)`;
    openCircle.setAttribute("r", "0");

    setTimeout(() => {
      // Phase 1: Close circular frame around the intro image + title
      const closeStart = performance.now();
      const stepClose = (now) => {
        const progress = Math.min(1, (now - closeStart) / CLOSE_MS);
        const eased = easeInOutCubic(progress);
        const r = Math.max(0, getMaxRadiusPx() * (1 - eased));
        splash.style.clipPath = `circle(${r.toFixed(1)}px at 50% 50%)`;

        if (progress < 1) {
          requestAnimationFrame(stepClose);
        } else {
          splash.classList.add("is-hidden");
          stage.classList.add("is-opening");

          // Brief beat at fully closed iris, then Phase 2: Open circular frame into the live app
          setTimeout(() => {
            const openStart = performance.now();
            const stepOpen = (nowOpen) => {
              const pOpen = Math.min(1, (nowOpen - openStart) / OPEN_MS);
              const easedOpen = easeInOutCubic(pOpen);
              const rOpen = getMaxRadiusPx() * easedOpen;
              openCircle.setAttribute("r", rOpen.toFixed(1));

              if (pOpen < 1) {
                requestAnimationFrame(stepOpen);
              } else {
                stage.classList.add("is-done");
              }
            };
            requestAnimationFrame(stepOpen);
          }, PAUSE_CLOSED_MS);
        }
      };
      requestAnimationFrame(stepClose);
    }, HOLD_MS);
  }

  runCircularIrisIntro();
  initMuscleChart();
  initSessionTable();
  connectTelemetry();
})();
