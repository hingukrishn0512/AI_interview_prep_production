// Browser-side webcam + MediaPipe Face Landmarker + tab/focus proctoring.
// Video frames never leave the user's device; only lightweight event metadata is uploaded.
export class ProctorMonitor {
  constructor({ videoEl, onStatusChange, onFaceState, onWarning, onViolationFlush }) {
    this.videoEl = videoEl;
    this.onStatusChange = onStatusChange || (() => {});
    this.onFaceState = onFaceState || (() => {});
    this.onWarning = onWarning || (() => {});
    this.onViolationFlush = onViolationFlush || (async () => {});

    this.stream = null;
    this.faceLandmarker = null;
    this.active = false;
    this.startedAt = 0;
    this.pendingEvents = [];
    this.lastEventAt = {};
    this.missingFrames = 0;
    this.multiFaceFrames = 0;
    this.awayFrames = 0;
    this.checkTimer = null;
    this.flushTimer = null;
    this.focusLossTimer = null;
    this.focusLossStartedAt = 0;
    this.lastVideoTime = -1;

    // Count tab/window focus loss only when it lasts longer than 3 seconds
    const scheduleFocusLossCheck = () => {
      if (!this.active) return;
      if (!this.focusLossStartedAt) this.focusLossStartedAt = Date.now();
      clearTimeout(this.focusLossTimer);
      this.focusLossTimer = setTimeout(() => {
        if (!this.active) return;
        const elapsed = Date.now() - (this.focusLossStartedAt || Date.now());
        if (elapsed < 3000) return;
        if (document.hidden) {
          this._record("tab_switch", "high", "Switched browser tab for over 3 seconds", elapsed);
        } else if (!document.hasFocus()) {
          this._record("window_blur", "medium", "Interview window lost focus for over 3 seconds", elapsed);
        }
      }, 3100);
    };

    const clearFocusLossCheck = () => {
      if (!document.hidden && document.hasFocus()) {
        clearTimeout(this.focusLossTimer);
        this.focusLossStartedAt = 0;
      }
    };

    this._onVisibility = () => {
      if (!this.active) return;
      if (document.hidden) {
        scheduleFocusLossCheck();
      } else {
        clearFocusLossCheck();
      }
    };
    this._onBlur = () => {
      if (!this.active) return;
      scheduleFocusLossCheck();
    };
    this._onFocus = () => {
      clearFocusLossCheck();
    };
    this._onPaste = () => {
      if (!this.active) return;
      this._record("paste_detected", "medium", "Clipboard paste detected during interview");
    };
  }

  async start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera and microphone access require a modern browser over HTTPS or localhost.");
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });

    this.videoEl.srcObject = this.stream;
    this.videoEl.muted = true;
    this.videoEl.playsInline = true;
    await new Promise((resolve) => {
      if (this.videoEl.readyState >= 1) return resolve();
      this.videoEl.onloadedmetadata = () => resolve();
      setTimeout(resolve, 1500);
    });
    await this.videoEl.play().catch(() => {});

    const videoTrack = this.stream.getVideoTracks()[0];
    if (videoTrack) {
      videoTrack.addEventListener("ended", () => {
        if (this.active) {
          this.onFaceState({ faces: 0, label: "Camera Disconnected", level: "danger" });
          this._record("camera_off", "high", "Camera feed disconnected");
        }
      });
      videoTrack.addEventListener("mute", () => {
        if (this.active) {
          this.onFaceState({ faces: 0, label: "Camera Muted", level: "warn" });
          this._record("camera_off", "medium", "Camera video track muted");
        }
      });
    }

    this.active = true;
    this.startedAt = Date.now();
    document.addEventListener("visibilitychange", this._onVisibility);
    window.addEventListener("blur", this._onBlur);
    window.addEventListener("focus", this._onFocus);
    document.addEventListener("paste", this._onPaste);

    this.onFaceState({ faces: 1, label: "Camera On • Calibrating...", level: "ok" });
    this.onStatusChange("Camera & Tab Monitor Active", "ok");
    this._initFaceDetector();

    this.checkTimer = setInterval(() => this._inspectFrame(), 450);
    this.flushTimer = setInterval(() => this.flush(), 4000);
    return this.stream;
  }

  async _initFaceDetector() {
    try {
      const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/+esm");
      const fileset = await vision.FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
      );
      // Use CPU delegate so Three.js WebGL context never contends with MediaPipe GPU readback.
      this.faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numFaces: 3,
        minFaceDetectionConfidence: 0.65,
        minFacePresenceConfidence: 0.65,
        minTrackingConfidence: 0.6,
      });
      if (this.active) {
        this.onStatusChange("AI Face & Tab Monitor Active", "ok");
      }
    } catch (err) {
      console.warn("MediaPipe FaceLandmarker unavailable, using camera+tab proctoring:", err);
      if (this.active) {
        this.onFaceState({ faces: 1, label: "Camera On • Tab Monitor Active", level: "ok" });
      }
    }
  }

  _inspectFrame() {
    if (!this.active) return;

    const videoTrack = this.stream?.getVideoTracks()?.[0];
    if (!videoTrack || videoTrack.readyState !== "live" || !videoTrack.enabled) {
      this.onFaceState({ faces: 0, label: "Camera Off", level: "danger" });
      this._record("camera_off", "high", "Camera must stay turned on during the interview");
      return;
    }

    if (this.videoEl.paused && this.videoEl.readyState >= 2) {
      this.videoEl.play().catch(() => {});
    }

    if (!this.faceLandmarker || this.videoEl.readyState < 2 || this.videoEl.videoWidth === 0) {
      return;
    }

    // Avoid duplicate detection on identical frame timestamp
    const vt = this.videoEl.currentTime;
    if (vt === this.lastVideoTime) return;
    this.lastVideoTime = vt;

    // 4s startup grace period while camera auto-exposure settles
    const warmedUp = Date.now() - this.startedAt > 4000;

    try {
      const res = this.faceLandmarker.detectForVideo(this.videoEl, performance.now());
      const faces = res?.faceLandmarks || [];

      if (faces.length === 0) {
        this.multiFaceFrames = 0;
        this.awayFrames = 0;
        this.missingFrames += 1;
        this.onFaceState({ faces: 0, label: "Face Not Visible — Center Camera", level: "warn" });
        // 7 * 450ms = 3.15s so brief flickers don't count as focus loss
        if (warmedUp && this.missingFrames >= 7) {
          this._record("face_missing", "medium", "Candidate not visible on camera", this.missingFrames * 450);
        }
      } else if (faces.length > 1) {
        this.missingFrames = 0;
        this.awayFrames = 0;
        this.multiFaceFrames += 1;
        if (this.multiFaceFrames >= 3) {
          this.onFaceState({ faces: faces.length, label: `${faces.length} Faces Detected`, level: "danger" });
          if (warmedUp) {
            this._record("multiple_faces", "high", `${faces.length} faces detected in camera frame`);
          }
        }
      } else {
        this.missingFrames = 0;
        this.multiFaceFrames = 0;

        const lm = faces[0];
        const leftEyeX = lm[33]?.x ?? 0.35;
        const rightEyeX = lm[263]?.x ?? 0.65;
        const noseX = lm[1]?.x ?? 0.5;
        const eyeSpan = Math.max(Math.abs(rightEyeX - leftEyeX), 0.05);
        const centerOffset = Math.abs(noseX - (leftEyeX + rightEyeX) / 2) / eyeSpan;

        if (centerOffset > 0.48) {
          this.awayFrames += 1;
          this.onFaceState({ faces: 1, label: "Look Toward Screen", level: "warn" });
          // 7 * 450ms = 3.15s before logging looking away
          if (warmedUp && this.awayFrames >= 7) {
            this._record("looking_away", "low", "Candidate looking away from screen", this.awayFrames * 450);
          }
        } else {
          this.awayFrames = 0;
          this.onFaceState({ faces: 1, label: "Camera On • Face Visible", level: "ok" });
        }
      }
    } catch (_) {}
  }

  _record(event_type, severity, detail, duration_ms = null) {
    const now = Date.now();
    if (this.lastEventAt[event_type] && now - this.lastEventAt[event_type] < 12000) {
      return;
    }
    this.lastEventAt[event_type] = now;
    this.pendingEvents.push({
      event_type,
      severity,
      detail,
      duration_ms: duration_ms ? Math.round(duration_ms) : null,
    });
    this.onWarning(detail, severity);
    this.onStatusChange(`Flag: ${detail}`, "warn");
  }

  async flush() {
    if (!this.pendingEvents.length) return;
    const batch = this.pendingEvents.splice(0, 50);
    try {
      await this.onViolationFlush(batch);
    } catch (_) {
      if (this.pendingEvents.length < 30) {
        this.pendingEvents.unshift(...batch);
      }
    }
  }

  async stop() {
    this.active = false;
    clearInterval(this.checkTimer);
    clearInterval(this.flushTimer);
    clearTimeout(this.focusLossTimer);
    this.focusLossStartedAt = 0;
    document.removeEventListener("visibilitychange", this._onVisibility);
    window.removeEventListener("blur", this._onBlur);
    window.removeEventListener("focus", this._onFocus);
    document.removeEventListener("paste", this._onPaste);
    await this.flush();
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.videoEl) {
      this.videoEl.srcObject = null;
    }
  }
}
