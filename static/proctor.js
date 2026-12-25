// Browser-side webcam + MediaPipe Face Landmarker camera coaching.
// Video frames never leave the user's device; only lightweight coaching metadata is recorded.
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
    this.awayFrames = 0;
    this.tiltFrames = 0;
    this.framingFrames = 0;
    this.totalInspectFrames = 0;
    this.goodEyeFrames = 0;
    this.goodPostureFrames = 0;
    this.checkTimer = null;
    this.flushTimer = null;
    this.focusLossTimer = null;
    this.focusLossStartedAt = 0;
    this.lastVideoTime = -1;

    const scheduleFocusLossCheck = () => {
      if (!this.active) return;
      if (!this.focusLossStartedAt) this.focusLossStartedAt = Date.now();
      clearTimeout(this.focusLossTimer);
      this.focusLossTimer = setTimeout(() => {
        if (!this.active) return;
        const elapsed = Date.now() - (this.focusLossStartedAt || Date.now());
        if (elapsed < 3000) return;
        if (document.hidden) {
          this._record("tab_switch", "low", "Switched away from practice tab", elapsed);
        } else if (!document.hasFocus()) {
          this._record("window_blur", "low", "Attention shifted away from interview window", elapsed);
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
  }

  getCoachingStats() {
    if (!this.totalInspectFrames) {
      return { eyeContactPct: 100, posturePct: 100 };
    }
    return {
      eyeContactPct: Math.round((100 * this.goodEyeFrames) / this.totalInspectFrames),
      posturePct: Math.round((100 * this.goodPostureFrames) / this.totalInspectFrames),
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
          this._record("camera_off", "medium", "Camera feed disconnected");
        }
      });
      videoTrack.addEventListener("mute", () => {
        if (this.active) {
          this.onFaceState({ faces: 0, label: "Camera Paused", level: "warn" });
          this._record("camera_off", "low", "Camera video track paused");
        }
      });
    }

    this.active = true;
    this.startedAt = Date.now();
    document.addEventListener("visibilitychange", this._onVisibility);
    window.addEventListener("blur", this._onBlur);
    window.addEventListener("focus", this._onFocus);

    this.onFaceState({ faces: 1, label: "Camera Coach • Getting ready...", level: "ok" });
    this.onStatusChange("Camera coach is starting", "ok");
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
        numFaces: 2,
        minFaceDetectionConfidence: 0.65,
        minFacePresenceConfidence: 0.65,
        minTrackingConfidence: 0.6,
      });
      if (this.active) {
        this.onStatusChange("Camera coach on • Eye contact & framing", "ok");
      }
    } catch (err) {
      console.warn("MediaPipe FaceLandmarker unavailable, using camera check:", err);
      if (this.active) {
        this.onFaceState({ faces: 1, label: "Camera On • Basic mode", level: "ok" });
      }
    }
  }

  _inspectFrame() {
    if (!this.active) return;

    const videoTrack = this.stream?.getVideoTracks()?.[0];
    if (!videoTrack || videoTrack.readyState !== "live" || !videoTrack.enabled) {
      this.onFaceState({ faces: 0, label: "Camera Off", level: "danger" });
      this._record("camera_off", "medium", "Turn your camera back on to get framing feedback");
      return;
    }

    if (this.videoEl.paused && this.videoEl.readyState >= 2) {
      this.videoEl.play().catch(() => {});
    }

    if (!this.faceLandmarker || this.videoEl.readyState < 2 || this.videoEl.videoWidth === 0) {
      return;
    }

    const vt = this.videoEl.currentTime;
    if (vt === this.lastVideoTime) return;
    this.lastVideoTime = vt;

    // 4s startup grace period while camera auto-exposure settles
    const warmedUp = Date.now() - this.startedAt > 4000;

    try {
      const res = this.faceLandmarker.detectForVideo(this.videoEl, performance.now());
      const faces = res?.faceLandmarks || [];
      if (warmedUp) this.totalInspectFrames += 1;

      if (faces.length === 0) {
        this.awayFrames = 0;
        this.tiltFrames = 0;
        this.framingFrames = 0;
        this.missingFrames += 1;
        this.onFaceState({ faces: 0, label: "Move Into Camera Frame", level: "warn" });
        if (warmedUp && this.missingFrames >= 7) {
          this._record("framing_off", "low", "Step back into the center of your camera frame", this.missingFrames * 450);
        }
        return;
      }

      this.missingFrames = 0;
      const lm = faces[0];
      const leftEye = lm[33] || { x: 0.35, y: 0.4 };
      const rightEye = lm[263] || { x: 0.65, y: 0.4 };
      const nose = lm[1] || { x: 0.5, y: 0.5 };
      const forehead = lm[10] || { x: 0.5, y: 0.25 };
      const chin = lm[152] || { x: 0.5, y: 0.78 };

      const eyeSpan = Math.max(Math.abs(rightEye.x - leftEye.x), 0.05);
      const midEyeX = (leftEye.x + rightEye.x) / 2;
      const midEyeY = (leftEye.y + rightEye.y) / 2;

      const yawOffset = Math.abs(nose.x - midEyeX) / eyeSpan;
      const verticalFaceSpan = Math.max(Math.abs(chin.y - midEyeY), 0.05);
      const pitchRatio = (nose.y - midEyeY) / verticalFaceSpan;
      const rollRatio = Math.abs(leftEye.y - rightEye.y) / eyeSpan;
      const faceHeight = Math.abs(chin.y - forehead.y);

      const eyeContactOff = yawOffset > 0.45 || pitchRatio < 0.14 || pitchRatio > 0.68;
      const tilted = rollRatio > 0.18;
      const badFraming = faceHeight > 0.72 || faceHeight < 0.16 || nose.x < 0.2 || nose.x > 0.8;

      if (warmedUp) {
        if (!eyeContactOff) this.goodEyeFrames += 1;
        if (!tilted && !badFraming) this.goodPostureFrames += 1;
      }

      if (eyeContactOff) {
        this.awayFrames += 1;
        this.onFaceState({ faces: 1, label: "Coach: Look at Camera", level: "warn" });
        if (warmedUp && this.awayFrames >= 7) {
          this._record("eye_contact", "low", "Keep steady eye contact toward the camera lens", this.awayFrames * 450);
        }
      } else {
        this.awayFrames = 0;
      }

      if (tilted) {
        this.tiltFrames += 1;
        if (!eyeContactOff) {
          this.onFaceState({ faces: 1, label: "Coach: Keep Head Level", level: "warn" });
        }
        if (warmedUp && this.tiltFrames >= 8) {
          this._record("head_posture", "low", "Sit upright and keep your head level with the screen", this.tiltFrames * 450);
        }
      } else {
        this.tiltFrames = 0;
      }

      if (badFraming) {
        this.framingFrames += 1;
        const framingTip = faceHeight > 0.72
          ? "Move slightly back so your head and shoulders fit cleanly"
          : faceHeight < 0.16
            ? "Move slightly closer to the camera"
            : "Sit centered in your camera frame";
        if (!eyeContactOff && !tilted) {
          this.onFaceState({ faces: 1, label: "Coach: Center in Frame", level: "warn" });
        }
        if (warmedUp && this.framingFrames >= 8) {
          this._record("framing_off", "low", framingTip, this.framingFrames * 450);
        }
      } else {
        this.framingFrames = 0;
      }

      if (!eyeContactOff && !tilted && !badFraming) {
        this.onFaceState({ faces: 1, label: "Great Eye Contact & Framing", level: "ok" });
      }
    } catch (_) {}
  }

  _record(event_type, severity, detail, duration_ms = null) {
    const now = Date.now();
    if (this.lastEventAt[event_type] && now - this.lastEventAt[event_type] < 14000) {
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
    this.onStatusChange(`Tip: ${detail}`, "warn");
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
