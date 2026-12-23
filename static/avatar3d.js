// Stylized 3D Front-3/4 Interviewer sitting at an office desk with laptop, mug, glasses, and lip-sync.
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
    this.scene.background = new THREE.Color(0x161b26);

    // 3/4 elevated office angle matching reference composition with full headroom & desk view
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 50);
    this.camera.position.set(0.95, 0.92, 3.35);
    this.camera.lookAt(0.0, 0.20, 0.15);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.domElement.style.display = "block";
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.container.appendChild(this.renderer.domElement);
    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => this.resize());
      this._ro.observe(this.container);
    }

    // Warm three-point studio lighting
    const hemi = new THREE.HemisphereLight(0xf8fafc, 0x27272a, 1.0);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.45);
    keyLight.position.set(2.4, 3.6, 3.4);
    keyLight.castShadow = true;
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.7);
    fillLight.position.set(-2.6, 1.8, 2.4);
    this.scene.add(fillLight);

    const laptopGlow = new THREE.PointLight(0x93c5fd, 0.55, 2.2);
    laptopGlow.position.set(0.15, 0.05, 0.85);
    this.laptopGlow = laptopGlow;
    this.scene.add(laptopGlow);

    // Materials
    const skinMat = new THREE.MeshStandardMaterial({ color: 0xf0ba92, roughness: 0.58, metalness: 0.02 });
    const hairMat = new THREE.MeshStandardMaterial({ color: 0x462c1e, roughness: 0.68, metalness: 0.04 });
    const suitMat = new THREE.MeshStandardMaterial({ color: 0x253855, roughness: 0.58, metalness: 0.06 });
    const shirtMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.5 });
    const tieMat = new THREE.MeshStandardMaterial({ color: 0x1680d8, roughness: 0.4, metalness: 0.08 });
    const chairMat = new THREE.MeshStandardMaterial({ color: 0x1d1f26, roughness: 0.7, metalness: 0.08 });
    const deskMat = new THREE.MeshStandardMaterial({ color: 0x9f6b47, roughness: 0.5, metalness: 0.05 });
    const metalMat = new THREE.MeshStandardMaterial({ color: 0xd4d4d8, roughness: 0.25, metalness: 0.65 });
    const darkMat = new THREE.MeshStandardMaterial({ color: 0x18181b, roughness: 0.4, metalness: 0.35 });
    const mugMat = new THREE.MeshStandardMaterial({ color: 0x6e6662, roughness: 0.45 });
    const glassesMat = new THREE.MeshStandardMaterial({ color: 0x181b22, roughness: 0.25, metalness: 0.6 });
    const lipMat = new THREE.MeshStandardMaterial({ color: 0xb96a5d, roughness: 0.5 });
    const scleraMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const irisMat = new THREE.MeshBasicMaterial({ color: 0x3b2618 });
    const pupilMat = new THREE.MeshBasicMaterial({ color: 0x09090b });
    const mouthCavityMat = new THREE.MeshBasicMaterial({ color: 0x3c1215 });
    const teethMat = new THREE.MeshBasicMaterial({ color: 0xfafafa });

    // --- Dark Leather Office Chair ---
    const chairBack = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.98, 0.12), chairMat);
    chairBack.position.set(0, 0.06, -0.44);
    chairBack.rotation.x = -0.06;
    this.scene.add(chairBack);

    const chairTop = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 0.12, 24), chairMat);
    chairTop.rotation.x = Math.PI / 2;
    chairTop.scale.set(1.0, 1.0, 0.4);
    chairTop.position.set(0, 0.55, -0.41);
    this.scene.add(chairTop);

    // --- Wooden Desk + Leg ---
    const deskTop = new THREE.Mesh(new THREE.BoxGeometry(2.7, 0.08, 1.35), deskMat);
    deskTop.position.set(0, -0.48, 0.72);
    deskTop.receiveShadow = true;
    this.scene.add(deskTop);

    const deskLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.85, 16), metalMat);
    deskLeg.position.set(1.05, -0.92, 1.15);
    this.scene.add(deskLeg);

    // --- Silver Open Laptop (angled so back lid stays below chest/collar) ---
    const laptopGroup = new THREE.Group();
    laptopGroup.position.set(0.24, -0.43, 0.80);
    laptopGroup.rotation.y = -0.34;
    this.scene.add(laptopGroup);

    const laptopBase = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.022, 0.50), metalMat);
    laptopGroup.add(laptopBase);

    const kbDeck = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.008, 0.32), darkMat);
    kbDeck.position.set(0, 0.013, -0.03);
    laptopGroup.add(kbDeck);

    const lidGroup = new THREE.Group();
    lidGroup.position.set(0, 0.012, 0.24);
    lidGroup.rotation.x = -0.26;
    laptopGroup.add(lidGroup);

    const laptopLid = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.44, 0.02), metalMat);
    laptopLid.position.set(0, 0.22, 0);
    lidGroup.add(laptopLid);

    const lidLogo = new THREE.Mesh(
      new THREE.CylinderGeometry(0.055, 0.055, 0.006, 24),
      new THREE.MeshStandardMaterial({ color: 0xe4e4e7, roughness: 0.2, metalness: 0.8 })
    );
    lidLogo.rotation.x = Math.PI / 2;
    lidLogo.position.set(0, 0.22, 0.011);
    lidGroup.add(lidLogo);

    // --- Coffee Mug ---
    const mug = new THREE.Mesh(new THREE.CylinderGeometry(0.082, 0.068, 0.16, 24), mugMat);
    mug.position.set(-0.62, -0.36, 0.86);
    this.scene.add(mug);

    const coffee = new THREE.Mesh(new THREE.CylinderGeometry(0.072, 0.072, 0.01, 20), darkMat);
    coffee.position.set(-0.62, -0.285, 0.86);
    this.scene.add(coffee);

    // --- Interviewer Character (angled gently toward camera/candidate) ---
    this.avatarRoot = new THREE.Group();
    this.avatarRoot.rotation.y = 0.14;
    this.scene.add(this.avatarRoot);

    // Rounded Suit Torso & Shoulders (no boxy cylinder corners)
    const torso = new THREE.Mesh(new THREE.SphereGeometry(0.37, 32, 24), suitMat);
    torso.position.set(0, -0.20, 0.0);
    torso.scale.set(1.10, 1.18, 0.66);
    this.avatarRoot.add(torso);

    // Crisp White Shirt V-Insert + Collar
    const shirtFront = new THREE.Mesh(new THREE.ConeGeometry(0.125, 0.36, 4), shirtMat);
    shirtFront.rotation.z = Math.PI;
    shirtFront.rotation.y = Math.PI / 4;
    shirtFront.position.set(0, 0.01, 0.20);
    shirtFront.scale.set(0.95, 1.0, 0.32);
    this.avatarRoot.add(shirtFront);

    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.12, 0.028, 12, 28), shirtMat);
    collar.rotation.x = Math.PI / 2;
    collar.position.set(0, 0.175, 0.03);
    this.avatarRoot.add(collar);

    // Blue Tie (clean knot + blade in front of shirt)
    const tieKnot = new THREE.Mesh(new THREE.SphereGeometry(0.038, 14, 12), tieMat);
    tieKnot.scale.set(1.0, 0.85, 0.55);
    tieKnot.position.set(0, 0.145, 0.232);
    const tieBlade = new THREE.Mesh(new THREE.BoxGeometry(0.056, 0.24, 0.016), tieMat);
    tieBlade.position.set(0, 0.01, 0.236);
    tieBlade.rotation.x = -0.14;
    this.avatarRoot.add(tieKnot, tieBlade);

    // Arms & Hands reaching naturally toward the laptop keyboard
    const armGeo = new THREE.CapsuleGeometry(0.078, 0.34, 8, 16);
    this.leftArm = new THREE.Group();
    this.leftArm.position.set(-0.34, 0.04, 0.03);
    const lArmMesh = new THREE.Mesh(armGeo, suitMat);
    lArmMesh.rotation.z = 0.22;
    lArmMesh.rotation.x = -0.82;
    lArmMesh.position.set(0.04, -0.17, 0.18);
    const lCuff = new THREE.Mesh(new THREE.CylinderGeometry(0.062, 0.062, 0.045, 16), shirtMat);
    lCuff.rotation.x = Math.PI / 2.2;
    lCuff.position.set(0.10, -0.34, 0.37);
    const lHand = new THREE.Mesh(new THREE.SphereGeometry(0.064, 16, 14), skinMat);
    lHand.scale.set(1.0, 0.70, 1.25);
    lHand.position.set(0.12, -0.38, 0.45);
    this.leftArm.add(lArmMesh, lCuff, lHand);

    this.rightArm = new THREE.Group();
    this.rightArm.position.set(0.34, 0.04, 0.03);
    const rArmMesh = new THREE.Mesh(armGeo, suitMat);
    rArmMesh.rotation.z = -0.22;
    rArmMesh.rotation.x = -0.82;
    rArmMesh.position.set(-0.04, -0.17, 0.18);
    const rCuff = new THREE.Mesh(new THREE.CylinderGeometry(0.062, 0.062, 0.045, 16), shirtMat);
    rCuff.rotation.x = Math.PI / 2.2;
    rCuff.position.set(-0.10, -0.34, 0.37);
    const rHand = new THREE.Mesh(new THREE.SphereGeometry(0.064, 16, 14), skinMat);
    rHand.scale.set(1.0, 0.70, 1.25);
    rHand.position.set(-0.12, -0.38, 0.45);
    this.rightArm.add(rArmMesh, rCuff, rHand);
    this.avatarRoot.add(this.leftArm, this.rightArm);

    // Neck
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.11, 0.20, 20), skinMat);
    neck.position.set(0, 0.24, 0.02);
    this.avatarRoot.add(neck);

    // --- Head Group ---
    this.headGroup = new THREE.Group();
    this.headGroup.position.set(0, 0.56, 0.03);
    this.avatarRoot.add(this.headGroup);

    const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.32, 36, 32), skinMat);
    headMesh.scale.set(0.90, 1.08, 0.94);
    this.headGroup.add(headMesh);

    // Ears
    const earGeo = new THREE.SphereGeometry(0.065, 16, 14);
    const earL = new THREE.Mesh(earGeo, skinMat);
    earL.scale.set(0.42, 0.95, 0.68);
    earL.position.set(-0.29, 0.0, -0.02);
    const earR = earL.clone();
    earR.position.x = 0.29;
    this.headGroup.add(earL, earR);

    // Subtle Nose
    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.038, 16, 14), skinMat);
    nose.scale.set(0.78, 0.95, 0.95);
    nose.position.set(0, -0.02, 0.305);
    this.headGroup.add(nose);

    // Sculpted Brown Hair (tilted BACKWARD so forehead, eyebrows, and eyes remain 100% clear)
    const hairBack = new THREE.Mesh(
      new THREE.SphereGeometry(0.328, 32, 24, 0, Math.PI * 2, 0, Math.PI * 0.54),
      hairMat
    );
    hairBack.scale.set(0.92, 1.08, 0.97);
    hairBack.rotation.x = 0.42;
    hairBack.position.set(0, 0.04, -0.03);
    this.headGroup.add(hairBack);

    const hairCrown = new THREE.Mesh(new THREE.SphereGeometry(0.24, 24, 20), hairMat);
    hairCrown.scale.set(1.16, 0.42, 1.04);
    hairCrown.position.set(0.02, 0.285, -0.01);
    hairCrown.rotation.z = -0.09;
    hairCrown.rotation.x = 0.14;
    this.headGroup.add(hairCrown);

    const templeGeo = new THREE.SphereGeometry(0.09, 14, 12);
    const templeL = new THREE.Mesh(templeGeo, hairMat);
    templeL.scale.set(0.45, 1.35, 0.85);
    templeL.position.set(-0.265, 0.09, -0.04);
    const templeR = templeL.clone();
    templeR.position.x = 0.265;
    this.headGroup.add(templeL, templeR);

    // Eyes
    this.leftEye = new THREE.Group();
    this.leftEye.position.set(-0.105, 0.045, 0.272);
    const lSclera = new THREE.Mesh(new THREE.SphereGeometry(0.050, 20, 16), scleraMat);
    lSclera.scale.set(1.0, 1.05, 0.52);
    const lIris = new THREE.Mesh(new THREE.SphereGeometry(0.028, 16, 14), irisMat);
    lIris.scale.set(1.0, 1.0, 0.5);
    lIris.position.z = 0.020;
    const lPupil = new THREE.Mesh(new THREE.SphereGeometry(0.015, 14, 12), pupilMat);
    lPupil.scale.set(1.0, 1.0, 0.45);
    lPupil.position.z = 0.028;
    const lHighlight = new THREE.Mesh(new THREE.SphereGeometry(0.0065, 8, 8), scleraMat);
    lHighlight.position.set(0.009, 0.010, 0.032);
    this.leftEye.add(lSclera, lIris, lPupil, lHighlight);

    this.rightEye = this.leftEye.clone();
    this.rightEye.position.x = 0.105;
    this.headGroup.add(this.leftEye, this.rightEye);

    // Eyebrows (cleanly visible above glasses on peach forehead)
    const browGeo = new THREE.CapsuleGeometry(0.012, 0.078, 6, 12);
    this.leftBrow = new THREE.Mesh(browGeo, hairMat);
    this.leftBrow.rotation.z = Math.PI / 2 + 0.09;
    this.leftBrow.position.set(-0.105, 0.132, 0.280);
    this.rightBrow = new THREE.Mesh(browGeo, hairMat);
    this.rightBrow.rotation.z = Math.PI / 2 - 0.09;
    this.rightBrow.position.set(0.105, 0.132, 0.280);
    this.headGroup.add(this.leftBrow, this.rightBrow);

    // Sleek Rectangular Glasses
    const glassesGroup = new THREE.Group();
    glassesGroup.position.set(0, 0.044, 0.312);
    this.headGroup.add(glassesGroup);

    const makeLensFrame = (x) => {
      const g = new THREE.Group();
      g.position.set(x, 0, 0);
      const topBar = new THREE.Mesh(new THREE.BoxGeometry(0.132, 0.011, 0.012), glassesMat);
      topBar.position.y = 0.042;
      const botBar = new THREE.Mesh(new THREE.BoxGeometry(0.128, 0.009, 0.012), glassesMat);
      botBar.position.y = -0.040;
      const leftSide = new THREE.Mesh(new THREE.BoxGeometry(0.010, 0.090, 0.012), glassesMat);
      leftSide.position.x = -0.062;
      const rightSide = new THREE.Mesh(new THREE.BoxGeometry(0.010, 0.090, 0.012), glassesMat);
      rightSide.position.x = 0.062;
      g.add(topBar, botBar, leftSide, rightSide);
      return g;
    };
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.046, 0.010, 0.012), glassesMat);
    bridge.position.y = 0.022;
    const armL = new THREE.Mesh(new THREE.BoxGeometry(0.009, 0.010, 0.24), glassesMat);
    armL.position.set(-0.168, 0.024, -0.12);
    const armR = armL.clone();
    armR.position.x = 0.168;
    glassesGroup.add(makeLensFrame(-0.105), makeLensFrame(0.105), bridge, armL, armR);

    // --- Friendly Smile & Articulated Lip-Sync Mouth ---
    this.mouthGroup = new THREE.Group();
    this.mouthGroup.position.set(0, -0.135, 0.285);
    this.headGroup.add(this.mouthGroup);

    this.mouthCavity = new THREE.Mesh(new THREE.SphereGeometry(0.052, 18, 14), mouthCavityMat);
    this.mouthCavity.scale.set(1.35, 0.08, 0.35);
    this.mouthCavity.position.z = -0.005;
    this.mouthGroup.add(this.mouthCavity);

    this.upperTeeth = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.014, 0.016), teethMat);
    this.upperTeeth.position.set(0, 0.010, 0.008);
    this.upperTeeth.visible = false;
    this.mouthGroup.add(this.upperTeeth);

    // Curved smile arcs for natural thin lips (no chunky sausage look)
    this.upperLip = new THREE.Mesh(
      new THREE.TorusGeometry(0.072, 0.0075, 8, 24, Math.PI * 0.62),
      lipMat
    );
    this.upperLip.rotation.z = Math.PI + (Math.PI - Math.PI * 0.62) / 2;
    this.upperLip.position.set(0, 0.062, 0.012);
    this.mouthGroup.add(this.upperLip);

    this.lowerLip = new THREE.Mesh(
      new THREE.TorusGeometry(0.072, 0.0085, 8, 24, Math.PI * 0.56),
      lipMat
    );
    this.lowerLip.rotation.z = Math.PI + (Math.PI - Math.PI * 0.56) / 2;
    this.lowerLip.position.set(0, 0.054, 0.011);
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
    const w = Math.max(this.container.clientWidth, 160);
    const h = Math.max(this.container.clientHeight, 160);
    if (this.renderer && this.camera) {
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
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
      this.avatarRoot.position.y = Math.sin(t * 1.4) * 0.010;

      if (this.state === "speaking") {
        this.headGroup.rotation.y = Math.sin(t * 1.6) * 0.065;
        this.headGroup.rotation.x = Math.sin(t * 2.6) * 0.028;
        this.headGroup.rotation.z = Math.sin(t * 1.1) * 0.020;
        this.leftBrow.position.y = 0.135 + this.smoothedVolume * 0.016;
        this.rightBrow.position.y = 0.135 + this.smoothedVolume * 0.016;
        this.laptopGlow.intensity = 0.55 + this.smoothedVolume * 0.30;
      } else if (this.state === "listening") {
        this.headGroup.rotation.y = Math.sin(t * 0.7) * 0.035;
        this.headGroup.rotation.x = 0.04 + Math.sin(t * 2.0) * (0.01 + this.smoothedVolume * 0.025);
        this.headGroup.rotation.z = 0.035;
        this.leftBrow.position.y = 0.132;
        this.rightBrow.position.y = 0.132;
        this.laptopGlow.intensity = 0.55;
      } else if (this.state === "thinking") {
        this.headGroup.rotation.y = 0.08 * Math.sin(t * 1.0);
        this.headGroup.rotation.x = -0.04;
        this.headGroup.rotation.z = -0.025;
        this.rightArm.position.y = 0.04 + Math.abs(Math.sin(t * 6.0)) * 0.010;
        this.laptopGlow.intensity = 0.75;
      } else {
        this.headGroup.rotation.y = Math.sin(t * 0.5) * 0.03;
        this.headGroup.rotation.x = 0;
        this.headGroup.rotation.z = 0;
        this.rightArm.position.y = 0.04;
        this.laptopGlow.intensity = 0.55;
      }

      // Lip-sync aperture
      const mouthOpen = this.state === "speaking" ? Math.min(1, this.smoothedVolume * 1.65) : 0;
      this.upperLip.position.y = 0.062 + mouthOpen * 0.012;
      this.lowerLip.position.y = 0.054 - mouthOpen * 0.046;
      this.mouthCavity.scale.set(1.25 - mouthOpen * 0.15, 0.08 + mouthOpen * 0.85, 0.35);
      this.mouthCavity.position.y = -0.005 - mouthOpen * 0.014;
      this.upperTeeth.visible = mouthOpen > 0.16;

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
      ctx.fillStyle = "#161B26";
      ctx.fillRect(0, 0, width, height);

      const cx = width / 2;
      const cy = height / 2;
      const pulse = Math.min(width, height) * 0.22 + this.smoothedVolume * 34;

      ctx.beginPath();
      ctx.arc(cx, cy, pulse, 0, Math.PI * 2);
      ctx.strokeStyle = this.state === "listening" ? "#3CC98E" : this.state === "thinking" ? "#9AA5B8" : "#5B8CFF";
      ctx.lineWidth = 3;
      ctx.stroke();

      ctx.fillStyle = "#EEF1F6";
      ctx.font = "600 14px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(this.state.toUpperCase(), cx, cy + 5);
    }
  }

  destroy() {
    this.destroyed = true;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    window.removeEventListener("resize", this._onResize);
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }
    if (this.renderer) this.renderer.dispose();
    this.container.innerHTML = "";
  }
}
