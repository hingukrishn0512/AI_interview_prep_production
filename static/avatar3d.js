// Stylized 3D Front-Facing Interviewer sitting at an office desk with laptop, mug, glasses, and lip-sync.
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
    this.scene.background = new THREE.Color(0x181a20);

    this.camera = new THREE.PerspectiveCamera(34, w / h, 0.1, 50);
    this.camera.position.set(0.18, 0.42, 3.25);
    this.camera.lookAt(0, 0.02, 0.15);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.container.appendChild(this.renderer.domElement);

    // Warm studio lighting
    const hemi = new THREE.HemisphereLight(0xf8fafc, 0x27272a, 0.95);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.55);
    keyLight.position.set(2.4, 3.6, 3.4);
    keyLight.castShadow = true;
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.65);
    fillLight.position.set(-2.6, 1.8, 2.2);
    this.scene.add(fillLight);

    const laptopGlow = new THREE.PointLight(0x93c5fd, 0.75, 2.5);
    laptopGlow.position.set(0, 0.05, 0.85);
    this.laptopGlow = laptopGlow;
    this.scene.add(laptopGlow);

    // Shared materials
    const skinMat = new THREE.MeshStandardMaterial({ color: 0xf1bc94, roughness: 0.55, metalness: 0.02 });
    const hairMat = new THREE.MeshStandardMaterial({ color: 0x4b3022, roughness: 0.65, metalness: 0.05 });
    const suitMat = new THREE.MeshStandardMaterial({ color: 0x253650, roughness: 0.6, metalness: 0.08 });
    const shirtMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.5 });
    const tieMat = new THREE.MeshStandardMaterial({ color: 0x1680d8, roughness: 0.4, metalness: 0.1 });
    const chairMat = new THREE.MeshStandardMaterial({ color: 0x1f2128, roughness: 0.7, metalness: 0.1 });
    const deskMat = new THREE.MeshStandardMaterial({ color: 0x9c6a47, roughness: 0.5, metalness: 0.06 });
    const metalMat = new THREE.MeshStandardMaterial({ color: 0xd4d4d8, roughness: 0.25, metalness: 0.65 });
    const darkMat = new THREE.MeshStandardMaterial({ color: 0x18181b, roughness: 0.4, metalness: 0.4 });
    const mugMat = new THREE.MeshStandardMaterial({ color: 0x6c6562, roughness: 0.45 });
    const glassesMat = new THREE.MeshStandardMaterial({ color: 0x1c202a, roughness: 0.25, metalness: 0.65 });
    const lipMat = new THREE.MeshStandardMaterial({ color: 0xc97b6b, roughness: 0.48 });
    const scleraMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const irisMat = new THREE.MeshBasicMaterial({ color: 0x3b2618 });
    const pupilMat = new THREE.MeshBasicMaterial({ color: 0x09090b });
    const mouthCavityMat = new THREE.MeshBasicMaterial({ color: 0x3d1316 });
    const teethMat = new THREE.MeshBasicMaterial({ color: 0xfafafa });

    // --- Office Chair (behind interviewer) ---
    const chairBack = new THREE.Mesh(new THREE.BoxGeometry(0.95, 1.15, 0.14), chairMat);
    chairBack.position.set(0, 0.05, -0.45);
    chairBack.rotation.x = -0.06;
    this.scene.add(chairBack);

    const chairHeadrest = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.47, 0.14, 24), chairMat);
    chairHeadrest.rotation.x = Math.PI / 2;
    chairHeadrest.scale.set(1.0, 1.0, 0.35);
    chairHeadrest.position.set(0, 0.62, -0.42);
    this.scene.add(chairHeadrest);

    // --- Wooden Desk + Leg ---
    const deskTop = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.09, 1.35), deskMat);
    deskTop.position.set(0, -0.48, 0.72);
    deskTop.receiveShadow = true;
    this.scene.add(deskTop);

    const deskLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.9, 16), metalMat);
    deskLeg.position.set(1.05, -0.95, 1.15);
    this.scene.add(deskLeg);

    // --- Silver Open Laptop on Desk (back lid facing candidate) ---
    const laptopGroup = new THREE.Group();
    laptopGroup.position.set(0.08, -0.42, 0.88);
    laptopGroup.rotation.y = -0.18;
    this.scene.add(laptopGroup);

    const laptopBase = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.024, 0.56), metalMat);
    laptopGroup.add(laptopBase);

    const kbDeck = new THREE.Mesh(new THREE.BoxGeometry(0.74, 0.008, 0.36), darkMat);
    kbDeck.position.set(0, 0.014, -0.03);
    laptopGroup.add(kbDeck);

    const lidGroup = new THREE.Group();
    lidGroup.position.set(0, 0.012, 0.27);
    lidGroup.rotation.x = -0.32;
    laptopGroup.add(lidGroup);

    const laptopLid = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.56, 0.022), metalMat);
    laptopLid.position.set(0, 0.28, 0);
    lidGroup.add(laptopLid);

    const lidLogo = new THREE.Mesh(
      new THREE.CylinderGeometry(0.065, 0.065, 0.006, 24),
      new THREE.MeshStandardMaterial({ color: 0xe4e4e7, roughness: 0.2, metalness: 0.8 })
    );
    lidLogo.rotation.x = Math.PI / 2;
    lidLogo.position.set(0, 0.28, 0.012);
    lidGroup.add(lidLogo);

    // --- Coffee Cup on Desk ---
    const mug = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.072, 0.17, 24), mugMat);
    mug.position.set(-0.72, -0.35, 0.92);
    this.scene.add(mug);

    const coffee = new THREE.Mesh(new THREE.CylinderGeometry(0.078, 0.078, 0.01, 20), darkMat);
    coffee.position.set(-0.72, -0.27, 0.92);
    this.scene.add(coffee);

    // --- Interviewer Character ---
    this.avatarRoot = new THREE.Group();
    this.scene.add(this.avatarRoot);

    // Torso / Suit Jacket
    const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.37, 0.72, 28), suitMat);
    torso.position.set(0, -0.18, 0.02);
    torso.scale.set(1.18, 1.0, 0.72);
    this.avatarRoot.add(torso);

    // White shirt V-front + Collar
    const shirtFront = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.42, 4), shirtMat);
    shirtFront.rotation.z = Math.PI;
    shirtFront.rotation.y = Math.PI / 4;
    shirtFront.position.set(0, -0.02, 0.21);
    shirtFront.scale.set(0.95, 1.0, 0.45);
    this.avatarRoot.add(shirtFront);

    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.145, 0.032, 12, 28), shirtMat);
    collar.rotation.x = Math.PI / 2;
    collar.position.set(0, 0.16, 0.04);
    this.avatarRoot.add(collar);

    // Blue Tie
    const tieKnot = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.065, 0.045), tieMat);
    tieKnot.position.set(0, 0.11, 0.24);
    const tieBlade = new THREE.Mesh(new THREE.ConeGeometry(0.055, 0.34, 4), tieMat);
    tieBlade.rotation.z = Math.PI;
    tieBlade.rotation.y = Math.PI / 4;
    tieBlade.scale.set(1.0, 1.0, 0.35);
    tieBlade.position.set(0, -0.08, 0.245);
    this.avatarRoot.add(tieKnot, tieBlade);

    // Arms & Hands resting toward laptop
    const armGeo = new THREE.CapsuleGeometry(0.085, 0.38, 8, 16);
    this.leftArm = new THREE.Group();
    this.leftArm.position.set(-0.36, 0.04, 0.06);
    const lArmMesh = new THREE.Mesh(armGeo, suitMat);
    lArmMesh.rotation.z = 0.28;
    lArmMesh.rotation.x = -0.78;
    lArmMesh.position.set(0.03, -0.18, 0.18);
    const lCuff = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.068, 0.05, 16), shirtMat);
    lCuff.rotation.x = Math.PI / 2.2;
    lCuff.position.set(0.09, -0.35, 0.37);
    const lHand = new THREE.Mesh(new THREE.SphereGeometry(0.072, 16, 14), skinMat);
    lHand.scale.set(1.05, 0.72, 1.25);
    lHand.position.set(0.11, -0.39, 0.45);
    this.leftArm.add(lArmMesh, lCuff, lHand);

    this.rightArm = new THREE.Group();
    this.rightArm.position.set(0.36, 0.04, 0.06);
    const rArmMesh = new THREE.Mesh(armGeo, suitMat);
    rArmMesh.rotation.z = -0.28;
    rArmMesh.rotation.x = -0.78;
    rArmMesh.position.set(-0.03, -0.18, 0.18);
    const rCuff = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.068, 0.05, 16), shirtMat);
    rCuff.rotation.x = Math.PI / 2.2;
    rCuff.position.set(-0.09, -0.35, 0.37);
    const rHand = new THREE.Mesh(new THREE.SphereGeometry(0.072, 16, 14), skinMat);
    rHand.scale.set(1.05, 0.72, 1.25);
    rHand.position.set(-0.11, -0.39, 0.45);
    this.rightArm.add(rArmMesh, rCuff, rHand);
    this.avatarRoot.add(this.leftArm, this.rightArm);

    // Neck
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.105, 0.125, 0.22, 20), skinMat);
    neck.position.set(0, 0.24, 0.02);
    this.avatarRoot.add(neck);

    // --- Head Group ---
    this.headGroup = new THREE.Group();
    this.headGroup.position.set(0, 0.56, 0.04);
    this.avatarRoot.add(this.headGroup);

    // Stylized Pixar-proportion head
    const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.34, 36, 32), skinMat);
    headMesh.scale.set(0.92, 1.12, 0.96);
    this.headGroup.add(headMesh);

    // Ears
    const earGeo = new THREE.SphereGeometry(0.072, 16, 14);
    const earL = new THREE.Mesh(earGeo, skinMat);
    earL.scale.set(0.45, 1.0, 0.72);
    earL.position.set(-0.31, 0.0, -0.02);
    const earR = earL.clone();
    earR.position.x = 0.31;
    this.headGroup.add(earL, earR);

    // Nose
    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.048, 16, 14), skinMat);
    nose.scale.set(0.85, 1.15, 1.1);
    nose.position.set(0, -0.015, 0.325);
    this.headGroup.add(nose);

    // Sculpted Brown Hair + Side-parted Quiff
    const hairBack = new THREE.Mesh(
      new THREE.SphereGeometry(0.348, 32, 24, 0, Math.PI * 2, 0, Math.PI * 0.58),
      hairMat
    );
    hairBack.scale.set(0.94, 1.12, 0.99);
    hairBack.rotation.x = -0.28;
    hairBack.position.set(0, 0.04, -0.02);
    this.headGroup.add(hairBack);

    const hairSweep = new THREE.Mesh(new THREE.SphereGeometry(0.22, 24, 20), hairMat);
    hairSweep.scale.set(1.38, 0.62, 1.18);
    hairSweep.position.set(0.03, 0.32, 0.06);
    hairSweep.rotation.z = -0.14;
    this.headGroup.add(hairSweep);

    // Eyes + Blinking Eyelids
    this.leftEye = new THREE.Group();
    this.leftEye.position.set(-0.115, 0.06, 0.285);
    const lSclera = new THREE.Mesh(new THREE.SphereGeometry(0.056, 20, 16), scleraMat);
    lSclera.scale.set(1.0, 1.05, 0.55);
    const lIris = new THREE.Mesh(new THREE.SphereGeometry(0.032, 16, 14), irisMat);
    lIris.scale.set(1.0, 1.0, 0.5);
    lIris.position.z = 0.022;
    const lPupil = new THREE.Mesh(new THREE.SphereGeometry(0.017, 14, 12), pupilMat);
    lPupil.scale.set(1.0, 1.0, 0.45);
    lPupil.position.z = 0.031;
    const lHighlight = new THREE.Mesh(new THREE.SphereGeometry(0.007, 8, 8), scleraMat);
    lHighlight.position.set(0.011, 0.012, 0.036);
    this.leftEye.add(lSclera, lIris, lPupil, lHighlight);

    this.rightEye = this.leftEye.clone();
    this.rightEye.position.x = 0.115;
    this.headGroup.add(this.leftEye, this.rightEye);

    // Eyebrows
    const browGeo = new THREE.CapsuleGeometry(0.016, 0.088, 6, 12);
    this.leftBrow = new THREE.Mesh(browGeo, hairMat);
    this.leftBrow.rotation.z = Math.PI / 2 + 0.08;
    this.leftBrow.position.set(-0.115, 0.145, 0.295);
    this.rightBrow = new THREE.Mesh(browGeo, hairMat);
    this.rightBrow.rotation.z = Math.PI / 2 - 0.08;
    this.rightBrow.position.set(0.115, 0.145, 0.295);
    this.headGroup.add(this.leftBrow, this.rightBrow);

    // Rectangular Dark Glasses
    const glassesGroup = new THREE.Group();
    glassesGroup.position.set(0, 0.058, 0.328);
    this.headGroup.add(glassesGroup);

    const makeLensFrame = (x) => {
      const g = new THREE.Group();
      g.position.set(x, 0, 0);
      const topBar = new THREE.Mesh(new THREE.BoxGeometry(0.145, 0.016, 0.018), glassesMat);
      topBar.position.y = 0.048;
      const botBar = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.013, 0.016), glassesMat);
      botBar.position.y = -0.046;
      const leftSide = new THREE.Mesh(new THREE.BoxGeometry(0.015, 0.105, 0.016), glassesMat);
      leftSide.position.x = -0.068;
      const rightSide = new THREE.Mesh(new THREE.BoxGeometry(0.015, 0.105, 0.016), glassesMat);
      rightSide.position.x = 0.068;
      g.add(topBar, botBar, leftSide, rightSide);
      return g;
    };
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.014, 0.016), glassesMat);
    bridge.position.y = 0.025;
    const armL = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.014, 0.26), glassesMat);
    armL.position.set(-0.185, 0.028, -0.13);
    const armR = armL.clone();
    armR.position.x = 0.185;
    glassesGroup.add(makeLensFrame(-0.115), makeLensFrame(0.115), bridge, armL, armR);

    // --- Articulated Lip-Sync Mouth (Cavity + Teeth + Upper/Lower Lips) ---
    this.mouthGroup = new THREE.Group();
    this.mouthGroup.position.set(0, -0.145, 0.305);
    this.headGroup.add(this.mouthGroup);

    this.mouthCavity = new THREE.Mesh(new THREE.SphereGeometry(0.062, 18, 14), mouthCavityMat);
    this.mouthCavity.scale.set(1.45, 0.15, 0.45);
    this.mouthCavity.position.z = -0.008;
    this.mouthGroup.add(this.mouthCavity);

    this.upperTeeth = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.018, 0.02), teethMat);
    this.upperTeeth.position.set(0, 0.012, 0.006);
    this.upperTeeth.visible = false;
    this.mouthGroup.add(this.upperTeeth);

    this.upperLip = new THREE.Mesh(new THREE.CapsuleGeometry(0.012, 0.115, 6, 14), lipMat);
    this.upperLip.rotation.z = Math.PI / 2;
    this.upperLip.position.set(0, 0.014, 0.015);
    this.mouthGroup.add(this.upperLip);

    this.lowerLip = new THREE.Mesh(new THREE.CapsuleGeometry(0.014, 0.105, 6, 14), lipMat);
    this.lowerLip.rotation.z = Math.PI / 2;
    this.lowerLip.position.set(0, -0.012, 0.014);
    this.mouthGroup.add(this.lowerLip);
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
    this.smoothedVolume += (this.volume - this.smoothedVolume) * 0.42;

    if (this.renderer && this.scene && this.camera && this.headGroup) {
      // Gentle breathing
      this.avatarRoot.position.y = Math.sin(t * 1.4) * 0.012;

      if (this.state === "speaking") {
        this.headGroup.rotation.y = Math.sin(t * 1.6) * 0.075;
        this.headGroup.rotation.x = Math.sin(t * 2.8) * 0.032;
        this.headGroup.rotation.z = Math.sin(t * 1.1) * 0.025;
        this.leftBrow.position.y = 0.148 + this.smoothedVolume * 0.02;
        this.rightBrow.position.y = 0.148 + this.smoothedVolume * 0.02;
        this.laptopGlow.intensity = 0.7 + this.smoothedVolume * 0.35;
      } else if (this.state === "listening") {
        this.headGroup.rotation.y = Math.sin(t * 0.7) * 0.04;
        this.headGroup.rotation.x = 0.05 + Math.sin(t * 2.0) * (0.01 + this.smoothedVolume * 0.03);
        this.headGroup.rotation.z = 0.045;
        this.leftBrow.position.y = 0.146;
        this.rightBrow.position.y = 0.146;
        this.laptopGlow.intensity = 0.75;
      } else if (this.state === "thinking") {
        this.headGroup.rotation.y = 0.1 * Math.sin(t * 1.0);
        this.headGroup.rotation.x = -0.05;
        this.headGroup.rotation.z = -0.03;
        this.rightArm.position.y = 0.04 + Math.abs(Math.sin(t * 6.0)) * 0.012;
        this.laptopGlow.intensity = 0.95;
      } else {
        this.headGroup.rotation.y = Math.sin(t * 0.5) * 0.035;
        this.headGroup.rotation.x = 0;
        this.headGroup.rotation.z = 0;
        this.rightArm.position.y = 0.04;
        this.laptopGlow.intensity = 0.7;
      }

      // Lip-sync aperture & width modulation
      const mouthOpen = this.state === "speaking" ? Math.min(1, this.smoothedVolume * 1.75) : 0;
      const mouthShapeWave = this.state === "speaking" ? Math.sin(t * 14) * 0.12 * this.smoothedVolume : 0;
      this.upperLip.position.y = 0.014 + mouthOpen * 0.022;
      this.lowerLip.position.y = -0.012 - mouthOpen * 0.052;
      this.upperLip.scale.set(1, 1 + mouthShapeWave, 1);
      this.lowerLip.scale.set(1, 1 - mouthShapeWave, 1);
      this.mouthCavity.scale.set(1.45 - mouthOpen * 0.15, 0.12 + mouthOpen * 0.95, 0.45);
      this.upperTeeth.visible = mouthOpen > 0.14;

      // Natural blinking
      this.blinkTimer += 0.016;
      if (!this.isBlinking && this.blinkTimer > 3.4) {
        this.isBlinking = true;
        this.blinkTimer = 0;
      }
      const blinkScale = this.isBlinking ? Math.max(0.08, Math.abs(Math.cos(this.blinkTimer * 22))) : 1;
      if (this.isBlinking && this.blinkTimer > 0.15) {
        this.isBlinking = false;
        this.blinkTimer = 0;
      }
      this.leftEye.scale.y = blinkScale;
      this.rightEye.scale.y = blinkScale;

      this.renderer.render(this.scene, this.camera);
    } else if (this.fallbackCanvas) {
      const ctx = this.fallbackCanvas.getContext("2d");
      const { width, height } = this.fallbackCanvas;
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#181a20";
      ctx.fillRect(0, 0, width, height);

      const cx = width / 2;
      const cy = height / 2;
      const pulse = Math.min(width, height) * 0.22 + this.smoothedVolume * 34;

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
    if (this.renderer) this.renderer.dispose();
    this.container.innerHTML = "";
  }
}
