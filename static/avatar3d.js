// 3D Studio Interviewer Avatar using Three.js with real-time lip-sync & fallback 2D visualizer.
export class InterviewerAvatar3D {
  constructor(container) {
    this.container = container;
    this.state = "idle"; // idle | speaking | listening | thinking
    this.volume = 0;
    this.smoothedVolume = 0;
    this.rafId = null;
    this.destroyed = false;
    this.blinkTimer = 0;
    this.isBlinking = false;
    this.fallbackCanvas = null;
    this._onResize = () => this.resize();
  }

  async init() {
    this.container.innerHTML = "";
    try {
      const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js");
      if (this.destroyed) return;
      this.THREE = THREE;
      this._initThree(THREE);
    } catch (err) {
      console.warn("Three.js unavailable, falling back to 2D studio visualizer:", err);
      this._initFallback2D();
    }
    window.addEventListener("resize", this._onResize);
    this._animate();
  }

  _initThree(THREE) {
    const w = Math.max(this.container.clientWidth, 320);
    const h = Math.max(this.container.clientHeight, 260);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x111114);

    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 50);
    this.camera.position.set(0, 0.25, 3.3);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.container.appendChild(this.renderer.domElement);

    // Studio three-point lighting
    const ambient = new THREE.AmbientLight(0xd4d4d8, 0.7);
    this.scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.8);
    keyLight.position.set(2.2, 3.0, 3.2);
    this.scene.add(keyLight);

    const rimLight = new THREE.PointLight(0x60a5fa, 1.8, 10);
    rimLight.position.set(-2.2, 1.2, -1.2);
    this.scene.add(rimLight);

    const fillLight = new THREE.PointLight(0xa78bfa, 0.9, 8);
    fillLight.position.set(2.0, -0.6, 1.5);
    this.scene.add(fillLight);

    // Materials
    const skinMat = new THREE.MeshStandardMaterial({ color: 0x2a2b32, roughness: 0.35, metalness: 0.25 });
    const trimMat = new THREE.MeshStandardMaterial({ color: 0x3f424e, roughness: 0.25, metalness: 0.65 });
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xe4e4e7 });
    const pupilMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const mouthMat = new THREE.MeshStandardMaterial({ color: 0x93c5fd, emissive: 0x1d4ed8, emissiveIntensity: 0.45, roughness: 0.3 });

    this.avatarRoot = new THREE.Group();
    this.scene.add(this.avatarRoot);

    // Shoulders / torso bust
    const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.85, 0.95, 32), trimMat);
    torso.position.set(0, -1.08, 0);
    this.avatarRoot.add(torso);

    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.035, 16, 48), mouthMat);
    collar.rotation.x = Math.PI / 2;
    collar.position.set(0, -0.64, 0.02);
    this.collar = collar;
    this.avatarRoot.add(collar);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.24, 0.42, 24), skinMat);
    neck.position.set(0, -0.45, 0);
    this.avatarRoot.add(neck);

    // Head group (for natural nod & tilt)
    this.headGroup = new THREE.Group();
    this.headGroup.position.set(0, 0.12, 0);
    this.avatarRoot.add(this.headGroup);

    const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.52, 36, 32), skinMat);
    cranium.scale.set(0.92, 1.08, 0.98);
    this.headGroup.add(cranium);

    // Subtle headset / interviewer mic piece
    const band = new THREE.Mesh(new THREE.TorusGeometry(0.52, 0.024, 12, 40, Math.PI * 1.1), trimMat);
    band.rotation.z = -0.05 * Math.PI;
    band.position.set(0, 0.05, 0);
    this.headGroup.add(band);

    const earL = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.07, 20), trimMat);
    earL.rotation.z = Math.PI / 2;
    earL.position.set(-0.5, 0.02, 0);
    const earR = earL.clone();
    earR.position.x = 0.5;
    this.headGroup.add(earL, earR);

    // Eyes + pupils
    this.eyesGroup = new THREE.Group();
    this.headGroup.add(this.eyesGroup);

    const eyeGeo = new THREE.SphereGeometry(0.068, 20, 16);
    const pupilGeo = new THREE.SphereGeometry(0.032, 16, 12);

    this.leftEye = new THREE.Group();
    this.leftEye.position.set(-0.17, 0.09, 0.45);
    const lEyeMesh = new THREE.Mesh(eyeGeo, eyeMat);
    lEyeMesh.scale.set(1.1, 0.72, 0.5);
    const lPupil = new THREE.Mesh(pupilGeo, pupilMat);
    lPupil.position.z = 0.028;
    this.leftEye.add(lEyeMesh, lPupil);

    this.rightEye = new THREE.Group();
    this.rightEye.position.set(0.17, 0.09, 0.45);
    const rEyeMesh = new THREE.Mesh(eyeGeo, eyeMat);
    rEyeMesh.scale.set(1.1, 0.72, 0.5);
    const rPupil = new THREE.Mesh(pupilGeo, pupilMat);
    rPupil.position.z = 0.028;
    this.rightEye.add(rEyeMesh, rPupil);

    this.eyesGroup.add(this.leftEye, this.rightEye);

    // Eyebrows
    const browGeo = new THREE.BoxGeometry(0.15, 0.024, 0.03);
    this.leftBrow = new THREE.Mesh(browGeo, eyeMat);
    this.leftBrow.position.set(-0.17, 0.2, 0.46);
    this.rightBrow = new THREE.Mesh(browGeo, eyeMat);
    this.rightBrow.position.set(0.17, 0.2, 0.46);
    this.headGroup.add(this.leftBrow, this.rightBrow);

    // Articulated Jaw + Glowing Lip Bar (lip-synced to TTS audio)
    this.jawGroup = new THREE.Group();
    this.jawGroup.position.set(0, -0.17, 0.41);
    this.headGroup.add(this.jawGroup);

    const chin = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.12, 0.16), skinMat);
    chin.position.set(0, -0.07, -0.02);
    this.jawGroup.add(chin);

    this.mouthBar = new THREE.Mesh(new THREE.CapsuleGeometry(0.024, 0.14, 8, 16), mouthMat);
    this.mouthBar.rotation.z = Math.PI / 2;
    this.mouthBar.position.set(0, 0.015, 0.06);
    this.jawGroup.add(this.mouthBar);

    // Subtle floating studio halo ring behind head
    const haloMat = new THREE.MeshBasicMaterial({ color: 0x27272a, wireframe: false, transparent: true, opacity: 0.6 });
    this.haloRing = new THREE.Mesh(new THREE.TorusGeometry(1.12, 0.012, 12, 72), haloMat);
    this.haloRing.position.set(0, 0.05, -0.75);
    this.scene.add(this.haloRing);
  }

  _initFallback2D() {
    const canvas = document.createElement("canvas");
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    this.container.appendChild(canvas);
    this.fallbackCanvas = canvas;
    this.resize();
  }

  setState(nextState) {
    this.state = nextState || "idle";
  }

  setVolume(vol) {
    this.volume = Math.max(0, Math.min(1, Number(vol) || 0));
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 280);
    const h = Math.max(this.container.clientHeight, 240);
    if (this.renderer && this.camera) {
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    }
    if (this.fallbackCanvas) {
      this.fallbackCanvas.width = w;
      this.fallbackCanvas.height = h;
    }
  }

  _animate() {
    if (this.destroyed) return;
    this.rafId = requestAnimationFrame(() => this._animate());

    const t = performance.now() * 0.001;
    this.smoothedVolume += (this.volume - this.smoothedVolume) * 0.35;

    if (this.renderer && this.scene && this.camera && this.headGroup) {
      // Natural idle breathing
      this.avatarRoot.position.y = Math.sin(t * 1.4) * 0.018;

      // State-based head expression & posture
      if (this.state === "speaking") {
        this.headGroup.rotation.y = Math.sin(t * 1.8) * 0.06;
        this.headGroup.rotation.x = Math.sin(t * 3.1) * 0.03;
        this.headGroup.rotation.z = Math.sin(t * 1.1) * 0.02;
        this.leftBrow.position.y = 0.205 + this.smoothedVolume * 0.025;
        this.rightBrow.position.y = 0.205 + this.smoothedVolume * 0.025;
        this.collar.material.emissive.setHex(0x2563eb);
        this.collar.material.emissiveIntensity = 0.5 + this.smoothedVolume * 0.9;
      } else if (this.state === "listening") {
        this.headGroup.rotation.y = Math.sin(t * 0.8) * 0.03;
        this.headGroup.rotation.x = 0.04 + Math.sin(t * 2.2) * (0.015 + this.smoothedVolume * 0.04);
        this.headGroup.rotation.z = 0.04;
        this.collar.material.emissive.setHex(0x10b981);
        this.collar.material.emissiveIntensity = 0.45 + this.smoothedVolume * 0.9;
      } else if (this.state === "thinking") {
        this.headGroup.rotation.y = 0.12 * Math.sin(t * 1.1);
        this.headGroup.rotation.x = -0.05;
        this.headGroup.rotation.z = -0.03;
        this.collar.material.emissive.setHex(0xa855f7);
        this.collar.material.emissiveIntensity = 0.45 + 0.3 * Math.sin(t * 4);
      } else {
        this.headGroup.rotation.y = Math.sin(t * 0.6) * 0.03;
        this.headGroup.rotation.x = 0;
        this.headGroup.rotation.z = 0;
        this.collar.material.emissive.setHex(0x3f3f46);
        this.collar.material.emissiveIntensity = 0.3;
      }

      // Lip-sync jaw + mouth aperture
      const mouthOpen = this.state === "speaking" ? Math.min(1, this.smoothedVolume * 1.65) : 0;
      this.jawGroup.position.y = -0.17 - mouthOpen * 0.065;
      this.mouthBar.scale.set(1 + mouthOpen * 0.85, 1 + mouthOpen * 0.15, 1 + mouthOpen * 0.45);

      // Periodic blinking
      this.blinkTimer += 0.016;
      if (!this.isBlinking && this.blinkTimer > 3.6) {
        this.isBlinking = true;
        this.blinkTimer = 0;
      }
      const blinkScale = this.isBlinking ? Math.max(0.08, Math.abs(Math.cos(this.blinkTimer * 20))) : 1;
      if (this.isBlinking && this.blinkTimer > 0.16) {
        this.isBlinking = false;
        this.blinkTimer = 0;
      }
      this.leftEye.scale.y = blinkScale;
      this.rightEye.scale.y = blinkScale;

      this.haloRing.rotation.z = t * 0.2;
      this.renderer.render(this.scene, this.camera);
    } else if (this.fallbackCanvas) {
      const ctx = this.fallbackCanvas.getContext("2d");
      const { width, height } = this.fallbackCanvas;
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#111114";
      ctx.fillRect(0, 0, width, height);

      const cx = width / 2;
      const cy = height / 2;
      const baseR = Math.min(width, height) * 0.22;
      const pulse = baseR + this.smoothedVolume * 36;

      ctx.beginPath();
      ctx.arc(cx, cy, pulse, 0, Math.PI * 2);
      ctx.strokeStyle = this.state === "listening" ? "#10b981" : this.state === "thinking" ? "#a855f7" : "#60a5fa";
      ctx.lineWidth = 3;
      ctx.stroke();

      ctx.fillStyle = "#e4e4e7";
      ctx.font = "600 14px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(this.state.toUpperCase(), cx, cy + 5);
    }
  }

  destroy() {
    this.destroyed = true;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    window.removeEventListener("resize", this._onResize);
    if (this.renderer) {
      this.renderer.dispose();
    }
    this.container.innerHTML = "";
  }
}
