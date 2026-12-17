// Browser-side webcam + MediaPipe Face Landmarker + tab/focus proctoring.
// Video frames never leave the user's device; only lightweight event metadata is uploaded.
export class ProctorMonitor {
  constructor({ videoEl, onStatusChange, onWarning, onViolationFlush }) {
    this.videoEl = videoEl;
    this.onStatusChange = onStatusChange || (() => {});
    this.onWarning = onWarning || (() => {});
    this.onViolationFlush = onViolationFlush || (async () => {});

    this.stream = null;
    this.faceLandmarker = null;
    this.active = false;
    this.pendingEvents = [];
    this.lastEventAt = {};
    this.missingSince = null;
    this.awaySince = null;
    this.checkTimer = null;
    this.flushTimer = null;

    this._onVisibility = () => {
      if (!this.active) return;
      if (document.hidden) {
        this._record("tab_switch", "high", "Switched browser tab during interview");
      }
    };
    this._onBlur = () => {
      if (!this.active) return;
      this._record("window_blur", "medium", "Interview window lost focus");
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
    await this.videoEl.play().catch(() => {});

    const videoTrack = this.stream.getVideoTracks()[0];
    if (videoTrack) {
      videoTrack.addEventListener("ended", () => {
        if (this.active) this._record("camera_off", "high", "Camera feed disconnected");
      });
      videoTrack.addEventListener("mute", () => {
        if (this.active) this._record("camera_off", "medium", "Camera video track muted");
      });
    }

    this.active = true;
    document.addEventListener("visibilitychange", this._onVisibility);
    window.addEventListener("blur", this._onBlur);
    document.addEventListener("paste", this._onPaste);

    this.onStatusChange("Camera & Tab Monitor Active", "ok");
    this._initFaceDetector();

    this.checkTimer = setInterval(() => this._inspectFrame(), 300);
    this.flushTimer = setInterval(() => this.flush(), 4000);
    return this.stream;
  }

  async _initFaceDetector() {
    try {
      const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/+esm");
      const fileset = await vision.FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
      );
      this.faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 3,
      });
      if (this.active) {
        this.onStatusChange("AI Face & Tab Monitor Active", "ok");
      }
    } catch (err) {
      console.warn("MediaPipe FaceLandmarker unavailable, using camera+tab proctoring:", err);
    }
  }

  _inspectFrame() {
    if (!this.active) return;

    const videoTrack = this.stream?.getVideoTracks()?.[0];
    if (!videoTrack || videoTrack.readyState !== "live" || !videoTrack.enabled) {
      this._record("camera_off", "high", "Camera must stay turned on during the interview");
      return;
    }

    if (!this.faceLandmarker || this.videoEl.readyState < 2) return;

    try {
      const res = this.faceLandmarker.detectForVideo(this.videoEl, performance.now());
      const faces = res?.faceLandmarks || [];
      const now = Date.now();

      if (faces.length === 0) {
        this.awaySince = null;
        if (!this.missingSince) this.missingSince = now;
        if (now - this.missingSince >= 2500) {
          this._record("face_missing", "medium", "Candidate not visible on camera", now - this.missingSince);
        }
      } else if (faces.length > 1) {
        this.missingSince = null;
        this.awaySince = null;
        this._record("multiple_faces", "high", `${faces.length} faces detected in camera frame`);
      } else {
        this.missingSince = null;
        // Estimate horizontal head turn from nose tip (1) vs outer eye corners (33, 263).
        const lm = faces[0];
        const leftEyeX = lm[33]?.x ?? 0.35;
        const rightEyeX = lm[263]?.x ?? 0.65;
        const noseX = lm[1]?.x ?? 0.5;
        const eyeSpan = Math.max(Math.abs(rightEyeX - leftEyeX), 0.05);
        const centerOffset = Math.abs(noseX - (leftEyeX + rightEyeX) / 2) / eyeSpan;

        if (centerOffset > 0.42) {
          if (!this.awaySince) this.awaySince = now;
          if (now - this.awaySince >= 2800) {
            this._record("looking_away", "low", "Candidate looking away from screen", now - this.awaySince);
          }
        } else {
          this.awaySince = null;
        }
      }
    } catch (_) {}
  }

  _record(event_type, severity, detail, duration_ms = null) {
    const now = Date.now();
    if (this.lastEventAt[event_type] && now - this.lastEventAt[event_type] < 5000) {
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
      // Re-queue on transient error (cap length so memory never grows)
      if (this.pendingEvents.length < 30) {
        this.pendingEvents.unshift(...batch);
      }
    }
  }

  async stop() {
    this.active = false;
    clearInterval(this.checkTimer);
    clearInterval(this.flushTimer);
    document.removeEventListener("visibilitychange", this._onVisibility);
    window.removeEventListener("blur", this._onBlur);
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
