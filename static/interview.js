import { InterviewerAvatar3D } from "./avatar3d.js";
import { ProctorMonitor } from "./proctor.js";

const bridge = () => window.CoachBridge;

let activeInterviewId = null;
let pendingSessionId = null;
let interviewEpoch = 0;
let activeAbortCtrl = null;
let isFinishing = false;
let isAvatarSpeaking = false;
let pendingInterrupted = false;
let pendingRetryAnswerForm = null;
let autoInterruptEnabled = false;
let recordVideoEnabled = false;
let videoRecorder = null;
let videoChunks = [];
let videoRecordStartMs = 0;
let activePlayerUrl = null;
let bargeInFrames = 0;
let avatar = null;
let proctor = null;
let mediaStream = null;
let audioCtx = null;
let micAnalyser = null;
let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;
let recordStartMs = 0;
let stabilitySamples = [];
let micMeterRaf = null;
let currentAudioEl = null;
let currentSpeakCancel = null;
let currentQuestionText = "";
let roomTimerInterval = null;
let roomStartedAtMs = 0;
let transcriptTurns = 0;
let previewStream = null;
let previewAudioCtx = null;
let previewAnalyser = null;
let previewMicRaf = null;

const el = (id) => document.getElementById(id);

// Hide app sidebar & chrome only while actively inside the live interview room
function setRoomFocusMode(active) {
  const shell = document.querySelector(".app-shell");
  if (shell) shell.classList.toggle("room-focus", Boolean(active));
  if (active && avatar) {
    requestAnimationFrame(() => avatar?.resize());
  }
}

function startRoomTimer() {
  stopRoomTimer();
  roomStartedAtMs = Date.now();
  const pill = el("iv-timer-pill");
  const update = () => {
    if (!pill) return;
    const secs = Math.max(0, Math.floor((Date.now() - roomStartedAtMs) / 1000));
    const mm = String(Math.floor(secs / 60)).padStart(2, "0");
    const ss = String(secs % 60).padStart(2, "0");
    pill.textContent = `${mm}:${ss}`;
  };
  update();
  roomTimerInterval = setInterval(update, 1000);
}

function stopRoomTimer() {
  if (roomTimerInterval) {
    clearInterval(roomTimerInterval);
    roomTimerInterval = null;
  }
}

function setInterviewerStatus(text, avatarState) {
  const statusEl = el("iv-avatar-status");
  if (statusEl) statusEl.textContent = text;
  if (avatar && avatarState) avatar.setState(avatarState);
}

function showProctorWarning(msg, severity) {
  const banner = el("iv-proctor-warning");
  if (!banner) return;
  banner.textContent = `Focus notice: ${msg}`;
  banner.style.display = "block";
  clearTimeout(banner._hideTimer);
  banner._hideTimer = setTimeout(() => {
    banner.style.display = "none";
  }, 4500);
}

function showInterviewError(msg, retryFn = null, retryLabel = "Retry answer") {
  const errEl = el("iv-error-banner");
  if (!errEl) return;
  errEl.innerHTML = "";
  if (!msg) {
    errEl.style.display = "none";
    return;
  }
  const txt = document.createElement("span");
  txt.textContent = msg;
  txt.style.flex = "1";
  errEl.appendChild(txt);
  if (typeof retryFn === "function") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "iv-retry-answer-btn";
    btn.className = "btn-action-small primary";
    btn.textContent = retryLabel;
    btn.addEventListener("click", () => retryFn());
    errEl.appendChild(btn);
  }
  errEl.style.display = "flex";
}

function updateCamTag(label, level = "ok") {
  const tag = el("iv-cam-tag");
  if (!tag) return;
  tag.textContent = label;
  tag.className = `iv-cam-tag ${level}`;
}

function updateIntegrityBadge(score) {
  const badge = el("iv-integrity-pill");
  if (!badge) return;
  badge.textContent = `Presence: ${score}%`;
  badge.classList.toggle("warn", score < 85);
}

function toggleTranscriptDrawer(open) {
  const drawer = el("iv-transcript-drawer");
  const backdrop = el("iv-transcript-backdrop");
  if (!drawer) return;
  const next = typeof open === "boolean" ? open : !drawer.classList.contains("open");
  drawer.classList.toggle("open", next);
  drawer.setAttribute("aria-hidden", next ? "false" : "true");
  if (backdrop) backdrop.classList.toggle("open", next);
}

function setSpeakBtnMode(mode) {
  const btn = el("iv-record-btn");
  if (!btn) return;
  btn.classList.remove("recording", "interrupt");
  if (mode === "preparing") {
    btn.disabled = true;
    btn.innerHTML = `Starting...`;
  } else if (mode === "speaking") {
    btn.disabled = false;
    btn.innerHTML = `Interrupt and answer`;
    btn.classList.add("interrupt");
  } else if (mode === "recording") {
    btn.disabled = false;
    btn.innerHTML = `Listening <span style="font-weight:500; opacity:0.85;">(tap to submit)</span>`;
    btn.classList.add("recording");
  } else if (mode === "analyzing") {
    btn.disabled = true;
    btn.innerHTML = `Thinking`;
  } else {
    btn.disabled = false;
    btn.innerHTML = `Start answering`;
  }
}

function stopSpeaking() {
  isAvatarSpeaking = false;
  bargeInFrames = 0;
  if (currentSpeakCancel) {
    currentSpeakCancel();
    currentSpeakCancel = null;
  }
  if (currentAudioEl) {
    try {
      currentAudioEl.onended = null;
      currentAudioEl.onerror = null;
      currentAudioEl.pause();
    } catch (_) {}
    currentAudioEl = null;
  }
  try { window.speechSynthesis?.cancel(); } catch (_) {}
  avatar?.setVolume(0);
}

function b64ToMp3Blob(b64) {
  const raw = atob(b64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Blob([bytes], { type: "audio/mpeg" });
}

async function speakText(text, epoch = interviewEpoch, inlineAudioB64 = null) {
  currentQuestionText = text;
  const qEl = el("iv-question-text");
  if (qEl) qEl.textContent = text;

  stopSpeaking();
  if (epoch !== interviewEpoch) return;

  isAvatarSpeaking = true;
  setSpeakBtnMode("speaking");
  setInterviewerStatus("Speaking", "speaking");
  const { authFetch, getApiBase } = bridge();

  try {
    let blob = null;
    if (inlineAudioB64) {
      blob = b64ToMp3Blob(inlineAudioB64);
    } else {
      const res = await authFetch(`${getApiBase()}/interview/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
        signal: activeAbortCtrl?.signal,
      });
      if (epoch !== interviewEpoch) return;
      if (!res.ok) throw new Error("TTS fallback");
      blob = await res.blob();
    }
    if (epoch !== interviewEpoch || !blob) return;

    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    currentAudioEl = audio;

    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === "suspended") {
      await audioCtx.resume().catch(() => {});
    }
    if (epoch !== interviewEpoch) {
      URL.revokeObjectURL(url);
      return;
    }

    const src = audioCtx.createMediaElementSource(audio);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.45;
    src.connect(analyser);
    analyser.connect(audioCtx.destination);

    const dataArr = new Uint8Array(analyser.frequencyBinCount);
    let playing = true;
    const pump = () => {
      if (!playing || epoch !== interviewEpoch) return;
      analyser.getByteFrequencyData(dataArr);
      // Focus on human speech formant range (~170 Hz - 3 kHz -> bins 2..36) for crisp syllable lip-sync
      let sum = 0;
      const startBin = 2;
      const endBin = Math.min(36, dataArr.length);
      for (let i = startBin; i < endBin; i++) sum += dataArr[i];
      const avg = sum / (endBin - startBin);
      const norm = avg < 10 ? 0 : Math.min(1, (avg - 10) / 85);
      avatar?.setVolume(norm);
      requestAnimationFrame(pump);
    };

    await new Promise((resolve) => {
      const cleanupAudio = () => {
        if (!playing) return;
        playing = false;
        currentSpeakCancel = null;
        URL.revokeObjectURL(url);
        resolve();
      };
      currentSpeakCancel = cleanupAudio;
      audio.onended = cleanupAudio;
      audio.onerror = cleanupAudio;
      audio.play().then(() => pump()).catch(cleanupAudio);
    });

    isAvatarSpeaking = false;
    avatar?.setVolume(0);
    if (epoch === interviewEpoch && !isRecording) {
      setSpeakBtnMode("idle");
      setInterviewerStatus("Your turn — speak or clarify", "idle");
    }
    return;
  } catch (err) {
    if (epoch !== interviewEpoch || err?.name === "AbortError") {
      isAvatarSpeaking = false;
      return;
    }
    // Graceful fallback: browser speechSynthesis + syllable-like lip cadence
    if ("speechSynthesis" in window) {
      await new Promise((resolve) => {
        const utt = new SpeechSynthesisUtterance(text);
        utt.rate = 1.0;
        let phase = 0;
        let simTimer = setInterval(() => {
          if (epoch !== interviewEpoch) return;
          phase += 0.55;
          const env = Math.max(0, 0.45 + 0.4 * Math.sin(phase) + (Math.random() - 0.5) * 0.25);
          avatar?.setVolume(env);
        }, 75);
        const done = () => {
          clearInterval(simTimer);
          currentSpeakCancel = null;
          avatar?.setVolume(0);
          resolve();
        };
        currentSpeakCancel = done;
        utt.onend = done;
        utt.onerror = done;
        window.speechSynthesis.speak(utt);
      });
    }
    isAvatarSpeaking = false;
    if (epoch === interviewEpoch && !isRecording) {
      setSpeakBtnMode("idle");
      setInterviewerStatus("Your turn — speak or clarify", "idle");
    }
  }
}

function startMicMeter() {
  if (!mediaStream) return;
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }

  const src = audioCtx.createMediaStreamSource(mediaStream);
  micAnalyser = audioCtx.createAnalyser();
  micAnalyser.fftSize = 256;
  src.connect(micAnalyser);

  const buf = new Uint8Array(micAnalyser.fftSize);
  const meterFill = el("iv-mic-fill");

  const tick = () => {
    if (!micAnalyser) return;
    micAnalyser.getByteTimeDomainData(buf);
    let sq = 0;
    for (let i = 0; i < buf.length; i++) {
      const v = (buf[i] - 128) / 128;
      sq += v * v;
    }
    const rms = Math.sqrt(sq / buf.length);
    const level = Math.min(1, rms * 4.5);
    if (meterFill) meterFill.style.width = `${Math.round(level * 100)}%`;

    if (isRecording) {
      avatar?.setVolume(level);
      stabilitySamples.push(level);
    } else if (autoInterruptEnabled && isAvatarSpeaking && !isFinishing && activeInterviewId) {
      // Hands-free voice barge-in when user speaks clearly over the avatar
      if (rms > 0.16) {
        bargeInFrames += 1;
        if (bargeInFrames >= 8) {
          bargeInFrames = 0;
          interruptAndRecord();
        }
      } else {
        bargeInFrames = Math.max(0, bargeInFrames - 1);
      }
    }
    micMeterRaf = requestAnimationFrame(tick);
  };
  tick();
}

function computeAudioStability() {
  if (stabilitySamples.length < 10) return null;
  const active = stabilitySamples.filter((v) => v > 0.04);
  if (active.length < 5) return 35;
  const speechRatio = active.length / stabilitySamples.length;
  const mean = active.reduce((a, b) => a + b, 0) / active.length;
  const variance = active.reduce((a, b) => a + (b - mean) ** 2, 0) / active.length;
  const std = Math.sqrt(variance);
  // Steady audible projection + minimal silent dropouts -> high stability score
  const score = Math.round(55 + speechRatio * 35 - Math.min(std * 60, 25));
  return Math.max(20, Math.min(100, score));
}

function interruptAndRecord() {
  if (!activeInterviewId || !mediaStream || isRecording) return;
  pendingInterrupted = true;
  stopSpeaking();
  startRecording(true);
}

function toggleRecording() {
  if (!activeInterviewId || !mediaStream) return;
  if (!isRecording) {
    if (isAvatarSpeaking) {
      interruptAndRecord();
    } else {
      pendingInterrupted = false;
      startRecording(false);
    }
  } else {
    stopAndSubmitRecording();
  }
}

function startRecording(wasInterrupted = false) {
  stopSpeaking();
  showInterviewError("");
  recordedChunks = [];
  stabilitySamples = [];
  const audioTracks = mediaStream.getAudioTracks();
  if (!audioTracks.length) {
    showInterviewError("No microphone audio track available. Check your browser microphone permission.");
    return;
  }

  const audioOnlyStream = new MediaStream(audioTracks);
  const mimeCandidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
  const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";

  mediaRecorder = mimeType ? new MediaRecorder(audioOnlyStream, { mimeType }) : new MediaRecorder(audioOnlyStream);
  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) recordedChunks.push(e.data);
  };
  mediaRecorder.start(250);
  isRecording = true;
  recordStartMs = Date.now();

  setSpeakBtnMode("recording");
  setInterviewerStatus(
    wasInterrupted ? "Interrupted — listening to you..." : "Listening to your answer...",
    "listening"
  );
}

async function stopAndSubmitRecording() {
  if (!mediaRecorder || !isRecording) return;
  isRecording = false;
  const durationSec = (Date.now() - recordStartMs) / 1000;
  const stability = computeAudioStability();

  setSpeakBtnMode("analyzing");
  setInterviewerStatus("Analyzing speech & answer...", "thinking");

  const blob = await new Promise((resolve) => {
    const finish = () => {
      const mType = mediaRecorder?.mimeType || "audio/webm";
      resolve(new Blob(recordedChunks, { type: mType }));
    };
    mediaRecorder.onstop = finish;
    if (mediaRecorder.state === "inactive") {
      finish();
    } else {
      mediaRecorder.stop();
    }
  });

  if (durationSec < 0.7 || blob.size < 400) {
    pendingInterrupted = false;
    setSpeakBtnMode("idle");
    setInterviewerStatus("Your turn — speak or clarify", "idle");
    showInterviewError("Recording was too short or empty. Please speak for at least 1-2 seconds and try again.");
    return;
  }

  const ext = blob.type.includes("mp4") ? "mp4" : blob.type.includes("ogg") ? "ogg" : "webm";
  const form = new FormData();
  form.append("audio", blob, `answer.${ext}`);
  form.append("duration_sec", String(durationSec.toFixed(1)));
  if (stability !== null) form.append("audio_stability", String(stability));
  form.append("was_interrupted", pendingInterrupted ? "true" : "false");
  pendingInterrupted = false;

  await submitAnswerForm(form);
}

async function submitTextAnswer() {
  const input = el("iv-text-input");
  const text = input?.value.trim();
  if (!text || !activeInterviewId) return;

  const interrupted = isAvatarSpeaking || pendingInterrupted;
  pendingInterrupted = false;
  stopSpeaking();
  showInterviewError("");
  input.value = "";
  setSpeakBtnMode("analyzing");
  el("iv-text-send-btn").disabled = true;
  setInterviewerStatus("Thinking...", "thinking");

  const form = new FormData();
  form.append("transcript_override", text);
  form.append("was_interrupted", interrupted ? "true" : "false");
  await submitAnswerForm(form);
}

async function submitAnswerForm(form) {
  const myEpoch = interviewEpoch;
  const { authFetch, getApiBase } = bridge();
  pendingRetryAnswerForm = null;
  showInterviewError("");
  setSpeakBtnMode("analyzing");
  const sendTextBtn = el("iv-text-send-btn");
  if (sendTextBtn) sendTextBtn.disabled = true;
  setInterviewerStatus("Thinking...", "thinking");
  try {
    const res = await authFetch(`${getApiBase()}/interview/${encodeURIComponent(activeInterviewId)}/answer`, {
      method: "POST",
      body: form,
      signal: activeAbortCtrl?.signal,
    });
    if (myEpoch !== interviewEpoch) return;
    if (!res.ok) {
      let msg = `Server error (${res.status}). Could not analyze answer.`;
      const rawText = await res.text().catch(() => "");
      try {
        const errBody = JSON.parse(rawText);
        if (typeof errBody.detail === "string") msg = errBody.detail;
        else if (Array.isArray(errBody.detail) && errBody.detail[0]?.msg) msg = errBody.detail[0].msg;
      } catch (_) {
        if (rawText && rawText.length < 200) msg = rawText;
      }
      const err = new Error(msg);
      err.status = res.status;
      err.canRetry = res.status >= 500 || res.status === 429;
      throw err;
    }
    const data = await res.json();
    if (myEpoch !== interviewEpoch) return;
    pendingRetryAnswerForm = null;
    renderTurnFeedback(data);

    el("iv-progress-pill").textContent = `Q${data.next_turn_index} / ${data.max_turns}`;
    await speakText(data.spoken_reply, myEpoch, data.audio_b64 || null);

    if (myEpoch === interviewEpoch && data.should_end && data.report) {
      await finishAndShowReport(data.report, activeInterviewId);
    }
  } catch (err) {
    if (myEpoch !== interviewEpoch || err?.name === "AbortError") return;
    const isAuthErr = /unauthorized/i.test(String(err?.message || ""));
    if (!isAuthErr && (err?.canRetry !== false)) {
      pendingRetryAnswerForm = form;
      showInterviewError(err.message || "Connection error. Your answer is kept.", () => {
        if (myEpoch === interviewEpoch && pendingRetryAnswerForm) {
          submitAnswerForm(pendingRetryAnswerForm);
        }
      });
    } else {
      showInterviewError(err.message);
    }
    setInterviewerStatus("Your turn — speak or clarify", "idle");
  } finally {
    if (myEpoch === interviewEpoch) {
      if (!isAvatarSpeaking && !isRecording) {
        setSpeakBtnMode("idle");
      }
      if (sendTextBtn) sendTextBtn.disabled = false;
    }
  }
}

function appendTranscriptItem(kind, speaker, text, meta = "") {
  const list = el("iv-transcript-list");
  if (!list || !text) return;
  const { escapeHtml } = bridge();
  if (transcriptTurns === 0) list.innerHTML = "";
  transcriptTurns += 1;
  const countEl = el("iv-transcript-count");
  if (countEl) countEl.textContent = `${transcriptTurns} ${transcriptTurns === 1 ? "entry" : "entries"}`;
  const toggleBtn = el("iv-transcript-toggle-btn");
  if (toggleBtn) toggleBtn.textContent = `Transcript (${transcriptTurns})`;

  const row = document.createElement("div");
  row.className = `iv-tr-item ${kind}`;
  row.innerHTML = `
    <div><strong>${escapeHtml(speaker)}:</strong> ${escapeHtml(text)}</div>
    ${meta ? `<div class="iv-tr-meta">${escapeHtml(meta)}</div>` : ""}
  `;
  list.appendChild(row);
  list.scrollTop = list.scrollHeight;
}

function renderTurnFeedback(data) {
  const box = el("iv-feedback-card");
  const { escapeHtml } = bridge();
  const m = data.metrics || {};

  // Update Live Transcript panel with candidate answer + interviewer reply
  appendTranscriptItem(
    "a",
    "You",
    data.transcript || "",
    `Pace ${m.wpm || 0} WPM • Fillers ${m.filler_count ?? 0}${data.correctness_score !== null ? ` • Score ${data.correctness_score}%` : ""}`
  );
  if (data.spoken_reply) {
    appendTranscriptItem("q", "Interviewer", data.spoken_reply);
  }

  if (!box) return;
  box.style.display = "block";
  box.innerHTML = `
    <div class="iv-fb-head">
      <span>${data.is_clarification ? "Clarification Answered" : "Last Turn Evaluation"}</span>
      <div class="iv-fb-badges">
        ${data.correctness_score !== null ? `<span class="iv-score-chip">Correctness: ${data.correctness_score}%</span>` : ""}
        <span class="iv-score-chip">Confidence: ${data.confidence_score ?? "-"}%</span>
        <span class="iv-score-chip">Delivery: ${data.communication_score ?? "-"}%</span>
      </div>
    </div>
    <div class="iv-fb-metrics">
      <span>Pace: <strong>${m.wpm || 0} WPM</strong></span>
      <span>Fillers: <strong>${m.filler_count ?? 0}</strong></span>
      <span>Long pauses: <strong>${m.pause_count ?? 0}</strong></span>
    </div>
    <p class="iv-fb-note">${escapeHtml(data.feedback || "")}</p>
  `;
}

function startFullVideoRecording() {
  videoChunks = [];
  if (!recordVideoEnabled || !mediaStream) return;
  const candidates = ["video/webm;codecs=vp8,opus", "video/webm", "video/mp4"];
  const mimeType = candidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";
  try {
    const opts = { videoBitsPerSecond: 350000, audioBitsPerSecond: 64000 };
    if (mimeType) opts.mimeType = mimeType;
    videoRecorder = new MediaRecorder(mediaStream, opts);
    videoRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) videoChunks.push(e.data);
    };
    videoRecorder.start(1000);
    videoRecordStartMs = Date.now();
    const recPill = el("iv-rec-pill");
    if (recPill) recPill.style.display = "inline-block";
  } catch (err) {
    console.warn("Full video recording unavailable:", err);
    videoRecorder = null;
  }
}

async function stopAndCollectVideoRecording() {
  if (!videoRecorder) return null;
  const rec = videoRecorder;
  videoRecorder = null;
  const dur = (Date.now() - videoRecordStartMs) / 1000;
  const blob = await new Promise((resolve) => {
    const finish = () => {
      const mType = rec.mimeType || "video/webm";
      resolve(videoChunks.length ? new Blob(videoChunks, { type: mType }) : null);
    };
    rec.onstop = finish;
    if (rec.state === "inactive") finish();
    else rec.stop();
  });
  videoChunks = [];
  if (!blob || blob.size < 512) return null;
  return { blob, durationSec: dur };
}

async function uploadVideoRecording(interviewId, recData) {
  if (!interviewId || !recData?.blob) return null;
  const { authFetch, getApiBase } = bridge();
  const ext = recData.blob.type.includes("mp4") ? "mp4" : "webm";
  const form = new FormData();
  form.append("video", recData.blob, `interview.${ext}`);
  form.append("duration_sec", String(recData.durationSec.toFixed(1)));
  const res = await authFetch(`${getApiBase()}/interview/${encodeURIComponent(interviewId)}/recording`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const e = await res.json().catch(() => ({}));
    throw new Error(e.detail || `Upload failed (${res.status})`);
  }
  return res.json();
}

async function finishInterviewEarly() {
  if (isFinishing) return;
  isFinishing = true;
  interviewEpoch += 1;
  stopSpeaking();

  if (mediaRecorder) {
    try {
      mediaRecorder.onstop = null;
      if (mediaRecorder.state !== "inactive") mediaRecorder.stop();
    } catch (_) {}
  }
  isRecording = false;

  const finishBtn = el("iv-finish-btn");
  if (finishBtn) {
    finishBtn.disabled = true;
    finishBtn.textContent = "Ending...";
  }

  // Abort any in-flight /start, /tts, or /answer fetch immediately
  if (activeAbortCtrl) {
    activeAbortCtrl.abort();
    activeAbortCtrl = null;
  }

  const iid = activeInterviewId;
  activeInterviewId = null;

  // If user clicked End immediately before /interview/start even created an ID, exit cleanly to Coach Chat
  if (!iid) {
    await stopAndCollectVideoRecording();
    await cleanupMedia();
    isFinishing = false;
    if (finishBtn) {
      finishBtn.disabled = false;
      finishBtn.textContent = "End";
    }
    bridge().showView("chat");
    return;
  }

  const recPromise = stopAndCollectVideoRecording();
  showInterviewError("");
  setInterviewerStatus("Generating final scorecard...", "thinking");
  const { authFetch, getApiBase } = bridge();
  try {
    const [res, recData] = await Promise.all([
      authFetch(`${getApiBase()}/interview/${encodeURIComponent(iid)}/finish`, { method: "POST" }),
      recPromise,
    ]);
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Failed (${res.status})`);
    }
    const report = await res.json();
    await finishAndShowReport(report, iid, recData);
  } catch (err) {
    showInterviewError("Could not finish interview: " + err.message);
  } finally {
    isFinishing = false;
    if (finishBtn) {
      finishBtn.disabled = false;
      finishBtn.textContent = "End";
    }
  }
}

function parseTurnFeedback(rawText) {
  const txt = String(rawText || "").trim();
  if (txt.startsWith("{")) {
    try {
      const obj = JSON.parse(txt);
      return {
        isStructured: true,
        good: obj.what_was_good || "",
        missing: obj.what_was_missing || "",
        better: obj.better_answer || "",
        summary: obj.summary || "",
      };
    } catch (_) {}
  }
  return { isStructured: false, summary: txt };
}

function formatProctorEventText(ev) {
  const map = {
    eye_contact: "Try looking steadily at the camera lens when speaking",
    looking_away: "Try looking steadily at the camera lens when speaking",
    head_posture: "Sit upright and keep your head level with the screen",
    framing_off: "Stay centered in frame with head and shoulders visible",
    face_missing: "Keep your face centered inside the camera frame",
    tab_switch: "Stay on this tab to keep visual flow smooth",
    window_blur: "Keep the interview window active while speaking",
    camera_off: "Camera was paused or turned off",
  };
  const base = ev.detail || map[ev.event_type] || "Camera coaching note";
  const secs = ev.duration_ms ? ` (${Math.max(1, Math.round(ev.duration_ms / 1000))}s)` : "";
  return `${base}${secs}`;
}

function scoreToneClass(score) {
  if (score === null || score === undefined) return "";
  if (score >= 75) return "good";
  if (score >= 55) return "mid";
  return "warn";
}

async function finishAndShowReport(report, completedInterviewId = null, preCollectedRec = null) {
  interviewEpoch += 1;
  activeInterviewId = null;
  const recData = preCollectedRec || (await stopAndCollectVideoRecording());
  await cleanupMedia();
  setRoomFocusMode(false);
  const hdr = el("iv-room-header");
  if (hdr) hdr.style.display = "none";
  if (el("iv-question-strip")) el("iv-question-strip").style.display = "none";
  if (el("iv-controls-bar")) el("iv-controls-bar").style.display = "none";
  toggleTranscriptDrawer(false);
  el("iv-proctor-warning").style.display = "none";
  el("iv-error-banner").style.display = "none";
  el("iv-room-stage").style.display = "none";
  const panel = el("iv-report-panel");
  panel.style.display = "flex";

  const { escapeHtml } = bridge();
  const answeredTurns = (report.turns || []).filter((t) => t.transcript);

  if (answeredTurns.length === 0) {
    panel.innerHTML = `
      <div class="iv-report-empty">
        <h2>You didn't answer any questions</h2>
        <p>Answer at least one question to see your scores and tips.</p>
        <div style="display:flex; gap:10px; flex-wrap:wrap; justify-content:center; margin-top:6px;">
          <button type="button" class="btn-action-small primary" id="iv-try-again-btn">Try again</button>
          <button type="button" class="btn-action-small" id="iv-back-chat-btn">Back to Chat</button>
          <button type="button" class="btn-action-small" id="iv-open-records-btn" style="display:none;">View in Records</button>
        </div>
        <span id="iv-rec-save-status" style="font-size:12px; color:var(--text-secondary);"></span>
      </div>
    `;
    el("iv-try-again-btn")?.addEventListener("click", () => {
      openMockInterviewBriefing(
        report.session_id || pendingSessionId || bridge().getThreadId(),
        report.interview_type || "mixed",
        report.difficulty || "medium"
      );
    });
  } else {
    const turnsHtml = answeredTurns
      .map((t) => {
        const fb = parseTurnFeedback(t.feedback_text);
        const feedbackSection = fb.isStructured
          ? `
            <div class="iv-turn-detail-grid">
              <div class="iv-turn-box good">
                <div class="iv-turn-box-label">What was good</div>
                <div>${escapeHtml(fb.good || "Clear answer.")}</div>
              </div>
              <div class="iv-turn-box missing">
                <div class="iv-turn-box-label">What was missing</div>
                <div>${escapeHtml(fb.missing || "Nothing major noted.")}</div>
              </div>
              <div class="iv-turn-box better" style="grid-column:1 / -1;">
                <div class="iv-turn-box-label">Better answer</div>
                <div>${escapeHtml(fb.better || fb.summary || "")}</div>
              </div>
            </div>
            <div class="iv-fb-metrics" style="margin-top:6px;">
              <span>Speed: <strong>${t.wpm ?? 0} words/min</strong></span>
              <span>Filler words: <strong>${t.filler_count ?? 0}</strong></span>
            </div>`
          : `<div class="iv-fb-note">${escapeHtml(fb.summary || "")}</div>`;

        return `
        <div class="iv-report-turn">
          <div class="iv-report-turn-q">Q${t.turn_index}: ${escapeHtml(t.question_text)}</div>
          <div><strong style="color:var(--text-secondary);">My answer:</strong> ${escapeHtml(t.transcript)}</div>
          <div class="iv-fb-metrics">
            <span>Answer score: <strong>${t.correctness_score ?? "-"}%</strong></span>
            <span>Confidence: <strong>${t.confidence_score ?? "-"}%</strong></span>
          </div>
          ${feedbackSection}
        </div>`;
      })
      .join("");

    const rawEvents = report.proctor_events || [];
    const eventsHtml =
      rawEvents.length > 0
        ? rawEvents.map((e) => `<li>${escapeHtml(formatProctorEventText(e))}</li>`).join("")
        : "<li>Great camera presence — steady eye contact, posture, and framing throughout.</li>";

    const roundLabelMap = {
      mixed: "MIXED (TECH + HR)",
      technical: "TECHNICAL",
      behavioral: "BEHAVIORAL",
      system_design: "SYSTEM DESIGN",
      ml_genai: "ML & GENAI",
      sql: "SQL",
    };
    const roundTitle = roundLabelMap[report.interview_type] || String(report.interview_type || "mixed").toUpperCase();

    panel.innerHTML = `
      <div class="iv-report-header">
        <div>
          <h2>Interview Scorecard</h2>
          <p style="color:var(--text-secondary); font-size:13px;">${escapeHtml(roundTitle)} • ${escapeHtml((report.difficulty || "medium").toUpperCase())} practice finished</p>
        </div>
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <span id="iv-rec-save-status" style="font-size:12px; color:var(--text-secondary);"></span>
          <button class="btn-action-small" id="iv-open-records-btn" style="display:none;">View in Records</button>
          <button class="btn-action-small" id="iv-export-pdf-btn">Export PDF</button>
          <button class="btn-action-small" id="iv-open-home-btn">Past Scores</button>
          <button class="btn-action-small primary" id="iv-try-again-btn">Practice Again</button>
          <button class="btn-action-small" id="iv-back-chat-btn">Back to Chat</button>
        </div>
      </div>
      <div class="iv-report-grid">
        <div class="iv-stat-box"><div class="label">Overall</div><div class="val ${scoreToneClass(report.overall_score)}">${report.overall_score ?? "-"}%</div></div>
        <div class="iv-stat-box"><div class="label">Answers</div><div class="val ${scoreToneClass(report.correctness_score)}">${report.correctness_score ?? "-"}%</div></div>
        <div class="iv-stat-box"><div class="label">Confidence</div><div class="val ${scoreToneClass(report.confidence_score)}">${report.confidence_score ?? "-"}%</div></div>
        <div class="iv-stat-box"><div class="label">Speaking</div><div class="val ${scoreToneClass(report.communication_score)}">${report.communication_score ?? "-"}%</div></div>
        <div class="iv-stat-box"><div class="label">Presence</div><div class="val ${scoreToneClass(report.integrity_score ?? 100)}">${report.integrity_score ?? 100}%</div></div>
      </div>
      <div class="iv-report-card">
        <h3>Summary</h3>
        <p style="white-space:pre-line; font-size:14px; color:var(--text-secondary); line-height:1.65;">${escapeHtml(report.summary_feedback || "")}</p>
      </div>
      <div class="iv-report-card">
        <h3>Your Answers</h3>
        ${turnsHtml}
      </div>
      <div class="iv-report-card">
        <h3>Camera &amp; Presence Coaching</h3>
        <ul class="iv-proctor-log">${eventsHtml}</ul>
      </div>
    `;
    el("iv-try-again-btn")?.addEventListener("click", () => {
      openMockInterviewBriefing(
        report.session_id || pendingSessionId || bridge().getThreadId(),
        report.interview_type || "mixed",
        report.difficulty || "medium"
      );
    });
  }

  el("iv-open-home-btn")?.addEventListener("click", () => {
    bridge().showView("home");
  });
  el("iv-export-pdf-btn")?.addEventListener("click", () => {
    window.print();
  });
  bridge().refreshPastInterviews?.();
  el("iv-back-chat-btn")?.addEventListener("click", () => {
    bridge().showView("chat");
  });
  el("iv-open-records-btn")?.addEventListener("click", () => {
    openRecordsView();
  });

  if (recData && (completedInterviewId || report.interview_id)) {
    const saveEl = el("iv-rec-save-status");
    const recBtn = el("iv-open-records-btn");
    if (saveEl) saveEl.textContent = "Saving recording to account Records...";
    uploadVideoRecording(completedInterviewId || report.interview_id, recData)
      .then(() => {
        if (saveEl) saveEl.textContent = "Video saved to Records ✓";
        if (recBtn) recBtn.style.display = "inline-block";
      })
      .catch((err) => {
        if (saveEl) saveEl.textContent = `Recording upload failed: ${err.message}`;
      });
  }
}

async function stopBriefingPreview() {
  cancelAnimationFrame(previewMicRaf);
  previewMicRaf = null;
  previewAnalyser = null;
  if (previewAudioCtx) {
    try { await previewAudioCtx.close(); } catch (_) {}
    previewAudioCtx = null;
  }
  if (previewStream) {
    previewStream.getTracks().forEach((t) => t.stop());
    previewStream = null;
  }
  const vid = el("iv-preview-video");
  if (vid) vid.srcObject = null;
  const fill = el("iv-preview-mic-fill");
  if (fill) fill.style.width = "0%";
}

async function startBriefingPreview() {
  await stopBriefingPreview();
  const statusTag = el("iv-preview-cam-status");
  const micLabel = el("iv-preview-mic-label");
  const vid = el("iv-preview-video");
  if (!navigator.mediaDevices?.getUserMedia) {
    if (statusTag) {
      statusTag.textContent = "Camera unavailable";
      statusTag.className = "iv-cam-tag warn";
    }
    return;
  }
  if (statusTag) {
    statusTag.textContent = "Requesting camera & mic...";
    statusTag.className = "iv-cam-tag";
  }
  try {
    previewStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 400 }, facingMode: "user" },
      audio: { echoCancellation: true, noiseSuppression: true },
    });
    if (vid) {
      vid.srcObject = previewStream;
      vid.muted = true;
      vid.playsInline = true;
      await vid.play().catch(() => {});
    }
    if (statusTag) {
      statusTag.textContent = "Camera ready";
      statusTag.className = "iv-cam-tag";
    }
    if (micLabel) micLabel.textContent = "Speak to test";

    const audioTracks = previewStream.getAudioTracks();
    if (audioTracks.length) {
      previewAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = previewAudioCtx.createMediaStreamSource(previewStream);
      previewAnalyser = previewAudioCtx.createAnalyser();
      previewAnalyser.fftSize = 256;
      src.connect(previewAnalyser);
      const buf = new Uint8Array(previewAnalyser.fftSize);
      const fill = el("iv-preview-mic-fill");
      const tick = () => {
        if (!previewAnalyser) return;
        previewAnalyser.getByteTimeDomainData(buf);
        let sq = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = (buf[i] - 128) / 128;
          sq += v * v;
        }
        const level = Math.min(1, Math.sqrt(sq / buf.length) * 4.8);
        if (fill) fill.style.width = `${Math.round(level * 100)}%`;
        if (micLabel && level > 0.12) micLabel.textContent = "Mic active ✓";
        previewMicRaf = requestAnimationFrame(tick);
      };
      tick();
    }
  } catch (err) {
    if (statusTag) {
      statusTag.textContent = "Allow camera & mic permission";
      statusTag.className = "iv-cam-tag danger";
    }
    if (micLabel) micLabel.textContent = "Permission needed";
  }
}

async function cleanupMedia() {
  toggleTranscriptDrawer(false);
  await stopBriefingPreview();
  stopRoomTimer();
  setRoomFocusMode(false);
  cancelAnimationFrame(micMeterRaf);
  micAnalyser = null;
  isRecording = false;
  pendingRetryAnswerForm = null;
  showInterviewError("");
  if (videoRecorder) {
    try {
      videoRecorder.onstop = null;
      if (videoRecorder.state !== "inactive") videoRecorder.stop();
    } catch (_) {}
    videoRecorder = null;
  }
  videoChunks = [];
  const recPill = el("iv-rec-pill");
  if (recPill) recPill.style.display = "none";
  if (mediaRecorder) {
    try {
      mediaRecorder.onstop = null;
      if (mediaRecorder.state !== "inactive") mediaRecorder.stop();
    } catch (_) {}
    mediaRecorder = null;
  }
  stopSpeaking();
  if (activeAbortCtrl) {
    activeAbortCtrl.abort();
    activeAbortCtrl = null;
  }
  if (proctor) {
    await proctor.stop();
    proctor = null;
  }
  if (avatar) {
    avatar.destroy();
    avatar = null;
  }
  mediaStream = null;
}

export async function openMockInterviewBriefing(
  sessionId,
  defaultType = "mixed",
  defaultDifficulty = "medium"
) {
  const { showView } = bridge();
  if (!sessionId) {
    alert("Start or select a practice session first.");
    return;
  }

  interviewEpoch += 1;
  activeInterviewId = null;
  isFinishing = false;
  pendingSessionId = sessionId;
  await cleanupMedia();

  showView("interview");
  el("iv-briefing-panel").style.display = "flex";
  el("iv-room-header").style.display = "none";
  el("iv-room-stage").style.display = "none";
  if (el("iv-question-strip")) el("iv-question-strip").style.display = "none";
  if (el("iv-controls-bar")) el("iv-controls-bar").style.display = "none";
  el("iv-report-panel").style.display = "none";
  el("iv-proctor-warning").style.display = "none";
  el("iv-error-banner").style.display = "none";

  if (el("iv-brief-type")) el("iv-brief-type").value = defaultType || "mixed";
  if (el("iv-brief-difficulty")) el("iv-brief-difficulty").value = defaultDifficulty || "medium";
  if (el("iv-brief-auto-interrupt")) el("iv-brief-auto-interrupt").checked = autoInterruptEnabled;
  const prefs = bridge().getPrefs?.();
  if (prefs && typeof prefs.autoRecord === "boolean") {
    recordVideoEnabled = prefs.autoRecord;
  }
  const consentEl = el("iv-consent-checkbox");
  if (consentEl) {
    consentEl.checked = false;
  }
  syncBeginConsentBtn();
  syncBriefRecordBtn();
  startBriefingPreview();
}

function syncBeginConsentBtn() {
  const btn = el("iv-begin-btn");
  const consent = el("iv-consent-checkbox");
  if (btn && consent) {
    btn.disabled = !consent.checked;
  }
}

function syncBriefRecordBtn() {
  const btn = el("iv-brief-record-btn");
  if (!btn) return;
  btn.classList.toggle("active", recordVideoEnabled);
  btn.textContent = recordVideoEnabled ? "● Record: ON" : "Record: OFF";
}

export async function startMockInterview(
  sessionId,
  interviewType = "mixed",
  difficulty = "medium"
) {
  const { authFetch, getApiBase, showView } = bridge();
  if (!sessionId) {
    alert("Start or select a practice session first.");
    return;
  }

  interviewEpoch += 1;
  const myEpoch = interviewEpoch;
  activeInterviewId = null;
  isFinishing = false;
  pendingInterrupted = false;

  await cleanupMedia();
  if (myEpoch !== interviewEpoch) return;

  activeAbortCtrl = new AbortController();
  showView("interview");
  setRoomFocusMode(true);
  el("iv-briefing-panel").style.display = "none";
  const hdr = el("iv-room-header");
  if (hdr) hdr.style.display = "flex";
  el("iv-room-stage").style.display = "";
  if (el("iv-question-strip")) el("iv-question-strip").style.display = "flex";
  if (el("iv-controls-bar")) el("iv-controls-bar").style.display = "flex";
  el("iv-report-panel").style.display = "none";
  el("iv-feedback-card").style.display = "none";
  el("iv-proctor-warning").style.display = "none";
  toggleTranscriptDrawer(false);
  transcriptTurns = 0;
  if (el("iv-transcript-count")) el("iv-transcript-count").textContent = "0 entries";
  if (el("iv-transcript-toggle-btn")) el("iv-transcript-toggle-btn").textContent = "Transcript (0)";
  if (el("iv-transcript-list")) {
    el("iv-transcript-list").innerHTML =
      `<div style="color:var(--text-muted); font-size:12.5px;">Your answers and interviewer replies will appear here live.</div>`;
  }
  showInterviewError("");
  setSpeakBtnMode("preparing");
  el("iv-text-send-btn").disabled = true;
  el("iv-finish-btn").disabled = false;
  el("iv-finish-btn").textContent = "End";
  el("iv-difficulty-pill").textContent = difficulty.toUpperCase();
  if (el("iv-live-auto-interrupt")) el("iv-live-auto-interrupt").checked = autoInterruptEnabled;
  updateCamTag("Initializing camera...", "ok");
  updateIntegrityBadge(100);
  startRoomTimer();

  avatar = new InterviewerAvatar3D(el("iv-avatar-canvas"));
  proctor = new ProctorMonitor({
    videoEl: el("iv-self-video"),
    onStatusChange: (txt, kind) => {
      const p = el("iv-proctor-status");
      if (p) {
        p.textContent = txt;
        p.className = `iv-proctor-status ${kind}`;
      }
    },
    onFaceState: ({ label, level }) => updateCamTag(label, level),
    onWarning: showProctorWarning,
    onViolationFlush: async (events) => {
      if (!activeInterviewId || myEpoch !== interviewEpoch) return;
      const r = await authFetch(`${getApiBase()}/interview/${encodeURIComponent(activeInterviewId)}/proctor-events`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events }),
      });
      if (r.ok && myEpoch === interviewEpoch) {
        const d = await r.json();
        updateIntegrityBadge(d.integrity_score);
      }
    },
  });

  setInterviewerStatus("Starting interview & camera...", "thinking");

  // Run 3D scene init, camera/mic acquisition, and backend /interview/start in parallel for <2s startup
  try {
    const [, stream, startRes] = await Promise.all([
      avatar.init(),
      proctor.start(),
      authFetch(`${getApiBase()}/interview/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          interview_type: interviewType,
          difficulty,
        }),
        signal: activeAbortCtrl.signal,
      }),
    ]);

    if (myEpoch !== interviewEpoch) {
      await cleanupMedia();
      return;
    }

    mediaStream = stream;
    startMicMeter();
    startFullVideoRecording();

    if (!startRes.ok) {
      const e = await startRes.json().catch(() => ({}));
      throw new Error(e.detail || "Could not start mock interview.");
    }
    const data = await startRes.json();
    if (myEpoch !== interviewEpoch) return;

    activeInterviewId = data.interview_id;
    el("iv-progress-pill").textContent = `Q${data.turn_index} / ${data.max_turns}`;
    el("iv-text-send-btn").disabled = false;
    appendTranscriptItem("q", "Interviewer", data.question_text);
    await speakText(data.question_text, myEpoch, data.audio_b64 || null);
  } catch (err) {
    if (myEpoch !== interviewEpoch || err?.name === "AbortError") return;
    await cleanupMedia();
    alert("Could not start interview: " + (err?.message || "Please try again."));
    showView("chat");
  }
}

function closeRecordsPlayer() {
  const card = el("records-player-card");
  const vid = el("records-video-el");
  if (vid) {
    vid.pause();
    vid.removeAttribute("src");
    vid.load();
  }
  if (activePlayerUrl) {
    URL.revokeObjectURL(activePlayerUrl);
    activePlayerUrl = null;
  }
  if (card) card.style.display = "none";
}

async function playRecording(recordingId, title) {
  const { authFetch, getApiBase } = bridge();
  const statusEl = el("records-status");
  if (statusEl) statusEl.textContent = "Loading video recording...";
  closeRecordsPlayer();
  try {
    const res = await authFetch(`${getApiBase()}/recordings/${encodeURIComponent(recordingId)}/video`);
    if (!res.ok) throw new Error("Could not load video.");
    const blob = await res.blob();
    activePlayerUrl = URL.createObjectURL(blob);
    const vid = el("records-video-el");
    const card = el("records-player-card");
    if (el("records-player-title")) el("records-player-title").textContent = title || "Recording Playback";
    if (vid) {
      vid.src = activePlayerUrl;
      vid.play().catch(() => {});
    }
    if (card) card.style.display = "flex";
    if (statusEl) statusEl.textContent = "";
  } catch (err) {
    if (statusEl) statusEl.textContent = err.message;
  }
}

async function downloadRecording(recordingId, title) {
  const { authFetch, getApiBase } = bridge();
  try {
    const res = await authFetch(`${getApiBase()}/recordings/${encodeURIComponent(recordingId)}/video`);
    if (!res.ok) throw new Error("Download failed.");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(title || "mock-interview").replace(/[^a-z0-9-_]+/gi, "_")}.webm`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    alert(err.message);
  }
}

async function deleteRecordingById(recordingId) {
  if (!confirm("Delete this saved interview video from your account?")) return;
  const { authFetch, getApiBase } = bridge();
  try {
    const res = await authFetch(`${getApiBase()}/recordings/${encodeURIComponent(recordingId)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error("Could not delete recording.");
    closeRecordsPlayer();
    await loadAccountRecords();
  } catch (err) {
    alert(err.message);
  }
}

const recordingThumbCache = new Map();

function applyThumbToCard(card, dataUrl) {
  const img = card?.querySelector(".rec-thumb-img");
  if (!img || !dataUrl) return;
  img.src = dataUrl;
  img.classList.add("ready");
}

function captureVideoFrameDataUrl(blob) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const v = document.createElement("video");
    let settled = false;
    const finish = (out) => {
      if (settled) return;
      settled = true;
      v.removeAttribute("src");
      v.load();
      URL.revokeObjectURL(url);
      resolve(out);
    };
    const timer = setTimeout(() => finish(null), 5000);
    v.muted = true;
    v.playsInline = true;
    v.preload = "metadata";
    v.onloadeddata = () => {
      try {
        v.currentTime = Math.min(0.4, (v.duration && isFinite(v.duration)) ? v.duration * 0.1 : 0.2);
      } catch (_) {
        drawFrame();
      }
    };
    const drawFrame = () => {
      clearTimeout(timer);
      try {
        const w = v.videoWidth || 320;
        const h = v.videoHeight || 180;
        const canvas = document.createElement("canvas");
        canvas.width = 320;
        canvas.height = Math.max(120, Math.round((320 * h) / Math.max(1, w)));
        canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
        finish(canvas.toDataURL("image/jpeg", 0.72));
      } catch (_) {
        finish(null);
      }
    };
    v.onseeked = drawFrame;
    v.onerror = () => { clearTimeout(timer); finish(null); };
    v.src = url;
  });
}

async function hydrateRecordingThumbnail(recordingId, card) {
  if (recordingThumbCache.has(recordingId)) {
    applyThumbToCard(card, recordingThumbCache.get(recordingId));
    return;
  }
  const { authFetch, getApiBase } = bridge();
  try {
    const res = await authFetch(`${getApiBase()}/recordings/${encodeURIComponent(recordingId)}/video`);
    if (!res.ok) return;
    const blob = await res.blob();
    const dataUrl = await captureVideoFrameDataUrl(blob);
    if (dataUrl && card.isConnected) {
      recordingThumbCache.set(recordingId, dataUrl);
      applyThumbToCard(card, dataUrl);
    }
  } catch (_) {}
}

async function loadAccountRecords() {
  const { authFetch, getApiBase, escapeHtml } = bridge();
  const listEl = el("records-list");
  const statusEl = el("records-status");
  if (!listEl) return;
  if (statusEl) statusEl.textContent = "Loading saved recordings...";
  listEl.innerHTML = Array.from({ length: 3 }, () => `<div class="hr-skel hr-skel-rec-card" aria-hidden="true"></div>`).join("");

  try {
    const res = await authFetch(`${getApiBase()}/recordings`);
    if (!res.ok) throw new Error("Couldn't fetch records.");
    const items = await res.json();
    listEl.innerHTML = "";
    if (!items.length) {
      if (statusEl) statusEl.textContent = "";
      listEl.innerHTML = `
        <div class="empty-doodle-box" style="grid-column:1 / -1; background:var(--bg-card); border:1px solid var(--border); border-radius:14px; padding:28px 20px;">
          <svg width="56" height="48" viewBox="0 0 56 48" fill="none" aria-hidden="true">
            <rect x="6" y="13" width="32" height="24" rx="5" stroke="#5B8CFF" stroke-width="2.2"/>
            <path d="M38 20L50 14V34L38 28V20Z" stroke="#5B8CFF" stroke-width="2.2" stroke-linejoin="round"/>
            <path d="M12 8C20 4 30 4 38 8" stroke="#FFC857" stroke-width="2.4" stroke-linecap="round"/>
            <circle cx="46" cy="9" r="2.2" fill="#FFC857"/>
          </svg>
          <div style="font-size:14.5px; font-weight:600; color:var(--text-primary);">No saved recordings yet</div>
          <div style="font-size:13px; color:var(--text-secondary); max-width:380px;">Switch <strong>Record Interview Video</strong> ON before starting a mock interview to review your camera presence and voice here.</div>
        </div>
      `;
      return;
    }
    if (statusEl) statusEl.textContent = `${items.length} saved recording(s) • Auto-deleted after 30 days`;

    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "rec-card";
      const mb = (item.size_bytes / (1024 * 1024)).toFixed(2);
      const dur = item.duration_sec ? `${Math.round(item.duration_sec)}s` : "-";
      const dt = item.created_at ? new Date(item.created_at).toLocaleString() : "";
      let expiryLabel = "";
      if (item.expires_at) {
        const daysLeft = Math.max(0, Math.ceil((new Date(item.expires_at).getTime() - Date.now()) / 86400000));
        expiryLabel = daysLeft === 0 ? " • Deletes today" : ` • Deletes in ${daysLeft}d`;
      }
      const scorecardBtnHtml = item.interview_id
        ? `<button type="button" class="btn-action-small primary rec-scorecard-btn">View scorecard</button>`
        : "";
      card.innerHTML = `
        <div class="rec-thumb-wrap" title="Play recording">
          <img class="rec-thumb-img" alt="Interview thumbnail">
          <div class="rec-thumb-placeholder"><span>Video Recording</span></div>
          <div class="rec-thumb-play">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"></polygon></svg>
          </div>
          <span class="rec-thumb-dur">${escapeHtml(dur)}</span>
        </div>
        <div class="rec-card-title">${escapeHtml(item.title)}</div>
        <div class="rec-card-meta">
          ${escapeHtml(item.interview_type.toUpperCase())} • ${escapeHtml((item.difficulty || "medium").toUpperCase())}<br>
          Duration: ${dur} • Size: ${mb} MB${escapeHtml(expiryLabel)}<br>
          ${escapeHtml(dt)}
        </div>
        <div class="rec-card-actions">
          ${scorecardBtnHtml}
          <button type="button" class="btn-action-small rec-play-btn">Watch</button>
          <button type="button" class="btn-action-small rec-dl-btn">Download</button>
          <button type="button" class="btn-action-small rec-del-btn">Delete</button>
        </div>
      `;
      card.querySelector(".rec-thumb-wrap").addEventListener("click", () => playRecording(item.id, item.title));
      card.querySelector(".rec-scorecard-btn")?.addEventListener("click", () => openSavedReportById(item.interview_id));
      card.querySelector(".rec-play-btn").addEventListener("click", () => playRecording(item.id, item.title));
      card.querySelector(".rec-dl-btn").addEventListener("click", () => downloadRecording(item.id, item.title));
      card.querySelector(".rec-del-btn").addEventListener("click", () => deleteRecordingById(item.id));
      listEl.appendChild(card);
      hydrateRecordingThumbnail(item.id, card);
    });
  } catch (err) {
    if (statusEl) statusEl.textContent = err.message;
  }
}

export async function openRecordsView() {
  bridge().showView("records");
  closeRecordsPlayer();
  await loadAccountRecords();
}

export async function openSavedReportById(interviewId) {
  if (!interviewId) return;
  const { authFetch, getApiBase, showView } = bridge();
  try {
    const res = await authFetch(`${getApiBase()}/interview/${encodeURIComponent(interviewId)}/report`);
    if (!res.ok) throw new Error("Couldn't load interview report.");
    const report = await res.json();
    showView("interview");
    el("iv-briefing-panel").style.display = "none";
    await finishAndShowReport(report, interviewId, null);
  } catch (err) {
    alert(err.message);
  }
}

function bindInterviewControls() {
  el("iv-preview-retry-btn")?.addEventListener("click", startBriefingPreview);
  el("iv-brief-record-btn")?.addEventListener("click", () => {
    recordVideoEnabled = !recordVideoEnabled;
    syncBriefRecordBtn();
  });
  el("iv-consent-checkbox")?.addEventListener("change", syncBeginConsentBtn);
  el("iv-begin-btn")?.addEventListener("click", () => {
    if (el("iv-consent-checkbox") && !el("iv-consent-checkbox").checked) return;
    const sid = pendingSessionId || bridge().getThreadId();
    const t = el("iv-brief-type")?.value || "mixed";
    const d = el("iv-brief-difficulty")?.value || "medium";
    autoInterruptEnabled = Boolean(el("iv-brief-auto-interrupt")?.checked);
    startMockInterview(sid, t, d);
  });
  el("iv-brief-cancel-btn")?.addEventListener("click", () => {
    bridge().showView("chat");
  });
  el("iv-live-auto-interrupt")?.addEventListener("change", (e) => {
    autoInterruptEnabled = Boolean(e.target.checked);
  });
  el("iv-record-btn")?.addEventListener("click", toggleRecording);
  el("iv-replay-btn")?.addEventListener("click", () => {
    if (currentQuestionText) speakText(currentQuestionText);
  });
  el("iv-finish-btn")?.addEventListener("click", finishInterviewEarly);
  el("iv-transcript-toggle-btn")?.addEventListener("click", () => toggleTranscriptDrawer());
  el("iv-transcript-close-btn")?.addEventListener("click", () => toggleTranscriptDrawer(false));
  el("iv-transcript-backdrop")?.addEventListener("click", () => toggleTranscriptDrawer(false));
  el("iv-text-send-btn")?.addEventListener("click", submitTextAnswer);
  el("iv-text-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitTextAnswer();
    }
  });
  el("records-refresh-btn")?.addEventListener("click", loadAccountRecords);
  el("records-back-btn")?.addEventListener("click", () => {
    const tid = bridge().getThreadId();
    bridge().showView(tid ? "chat" : "setup");
  });
  el("records-player-close")?.addEventListener("click", closeRecordsPlayer);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bindInterviewControls);
} else {
  bindInterviewControls();
}

window.openMockInterviewBriefing = openMockInterviewBriefing;
window.startMockInterview = startMockInterview;
window.cleanupMockInterview = cleanupMedia;
window.openRecordsView = openRecordsView;
window.closeRecordsPlayer = closeRecordsPlayer;
window.openSavedReportById = openSavedReportById;
