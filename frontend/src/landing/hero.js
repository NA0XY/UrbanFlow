/**
 * hero.js - UrbanFlow Landing Hero Section
 *
 * TEXTURE DOWNLOADS (place in frontend/public/textures/):
 *   earth-day.jpg       https://visibleearth.nasa.gov/images/73909/
 *   earth-night.jpg     https://visibleearth.nasa.gov/images/55167/
 *   earth-specular.jpg  https://planetpixelemporium.com/earth8081.html
 *   earth-normal.jpg    https://planetpixelemporium.com/earth8081.html
 *   earth-clouds.png    https://planetpixelemporium.com/earth8081.html
 *   cloud-particle.png  Generate once with canvas script (64x64 radial gradient)
 *
 * MAPBOX TOKEN:
 *   Set VITE_MAPBOX_TOKEN in frontend/.env
 *
 * DEPENDENCIES:
 *   three
 *   gsap
 *   mapbox-gl
 *   @deck.gl/core
 *   @deck.gl/geo-layers
 *   @deck.gl/mapbox
 *   h3-js
 */

import * as THREE from 'three';
import { gsap } from 'gsap';
import mapboxgl from 'mapbox-gl';
import { H3HexagonLayer } from '@deck.gl/geo-layers';
import { MapboxOverlay } from '@deck.gl/mapbox';
import { latLngToCell, gridDisk } from 'h3-js';

import {
  ATMOSPHERE_VERT, ATMOSPHERE_FRAG,
  CLOUD_VERT, CLOUD_FRAG,
  EARTH_VERT, EARTH_FRAG,
} from './hero-shaders.js';

// ---------------------------------------------------------------------------
// CONSTANTS
// ---------------------------------------------------------------------------

const EARTH_RADIUS = 120;    // +20% scale for dominant hero
const ATMOS_RADIUS = 124.2;
const CAM_START_X = -30;     // shifts Earth slightly to the right in frame
const CAM_START_Z = 340;
const CAM_ZOOM_Z = 130;      // inside cloud layer after scale-up
const EARTH_ROTATE_SPEED = 0.0018;
const STAR_COUNT = 14000;
const TEXTURE_REV = '20260506c';

const MOBILE_UA = /Mobi|Android|iPhone|iPad/i;

// Cities config - mirrors configs/cities.yaml
const CITIES = [
  { id: 'bengaluru', label: 'Bengaluru', center: [77.5946, 12.9716], zoom: 11, pitch: 45 },
  { id: 'mumbai', label: 'Mumbai', center: [72.8777, 19.076], zoom: 11, pitch: 40 },
  { id: 'delhi', label: 'Delhi', center: [77.1025, 28.7041], zoom: 10, pitch: 35 },
  { id: 'chennai', label: 'Chennai', center: [80.2707, 13.0827], zoom: 11, pitch: 40 },
  { id: 'hyderabad', label: 'Hyderabad', center: [78.4867, 17.385], zoom: 11, pitch: 40 },
];

// State machine
const STATES = {
  SPACE: 'STATE_SPACE',
  ZOOMING: 'STATE_ZOOMING',
  CLOUDS: 'STATE_CLOUDS',
  MAP: 'STATE_MAP',
};

// ---------------------------------------------------------------------------
// MODULE STATE
// ---------------------------------------------------------------------------

let currentState = STATES.SPACE;
let scene;
let camera;
let renderer;
let clock;
let earth;
let earthMat;
let atmosphere;
let cloudSystem;
let stars;
let mapboxMap = null;
let deckOverlay = null;
let animFrameId = null;
let isGlobeHovered = false;
let isMobileFallback = false;

let intersectionObserver = null;

const cleanupFns = [];

// DOM refs - assigned in initHero()
let heroSection;
let canvas;
let heroLoader;
let pulseRing;
let cloudBackdrop;
let cityPopup;
let mapWrap;
let mapCityName;
let mapBackBtn;

function addCleanup(fn) {
  cleanupFns.push(fn);
}

function listen(target, type, handler, options) {
  if (!target) return;
  target.addEventListener(type, handler, options);
  addCleanup(() => target.removeEventListener(type, handler, options));
}

// ---------------------------------------------------------------------------
// ENTRY POINT
// ---------------------------------------------------------------------------

/**
 * initHero()
 * Call this once after DOM is ready.
 * Sets up Three.js scene, starts render loop, wires UI events.
 */
export async function initHero() {
  // Grab DOM refs
  heroSection = document.getElementById('hero-section');
  canvas = document.getElementById('hero-canvas');
  heroLoader = document.getElementById('hero-loader');
  pulseRing = document.getElementById('pulse-ring');
  cloudBackdrop = document.getElementById('cloud-backdrop');
  cityPopup = document.getElementById('city-popup');
  mapWrap = document.getElementById('map-wrap');
  mapCityName = document.getElementById('map-city-name');
  mapBackBtn = document.getElementById('map-back-btn');

  if (!heroSection || !canvas || !heroLoader || !cityPopup || !mapWrap) {
    console.warn('[UrbanFlow] Missing hero DOM nodes. initHero() skipped.');
    return;
  }

  document.body.classList.remove('uf-in-clouds');

  // Initial UI state
  gsap.set(cityPopup, { opacity: 0, y: 0 });
  gsap.set(mapWrap, { opacity: 0 });
  if (cloudBackdrop) gsap.set(cloudBackdrop, { opacity: 0 });

  // Mobile fallback: static image instead of Three.js
  isMobileFallback = MOBILE_UA.test(navigator.userAgent);
  if (isMobileFallback) {
    canvas.style.backgroundImage = 'url(/textures/earth-hero-fallback.jpg)';
    canvas.style.backgroundSize = 'cover';
    canvas.style.backgroundPosition = 'center';
    canvas.style.backgroundRepeat = 'no-repeat';
    canvas.style.cursor = 'default';
    heroLoader.classList.add('uf-loaded');
    setTimeout(() => heroLoader.remove(), 800);
    runEntranceAnimation();
    return;
  }

  // Build Three.js scene
  setupScene();
  setupLights();
  await setupEarth(); // async: waits for textures
  setupAtmosphere();
  setupStars();
  setupClouds(); // starts invisible

  // UI events
  setupCanvasHover();
  setupCitySelector();
  listen(mapBackBtn, 'click', backToSpace);
  setupIntersectionPause();

  // Start render loop
  clock = new THREE.Clock();
  renderLoop();

  // Hide loader
  heroLoader.classList.add('uf-loaded');
  setTimeout(() => heroLoader.remove(), 1000);

  runEntranceAnimation();
}

function runEntranceAnimation() {
  const tl = gsap.timeline({ delay: 0.4 });

  tl.fromTo('.uf-nav', {
    y: -16,
    opacity: 0,
  }, {
    y: 0,
    opacity: 1,
    duration: 0.8,
    ease: 'power2.out',
  }, 0);

  tl.fromTo('#word-urban .uf-word-main', {
    x: -40,
    opacity: 0,
  }, {
    x: 0,
    opacity: 1,
    duration: 1.0,
    ease: 'power3.out',
  }, 0.1);

  tl.fromTo('#word-flow .uf-word-main', {
    x: 40,
    opacity: 0,
  }, {
    x: 0,
    opacity: 1,
    duration: 1.0,
    ease: 'power3.out',
  }, 0.1);

  tl.to('#word-urban', {
    opacity: 1,
    duration: 0.1,
  }, 0.1);

  tl.to('#word-flow', {
    opacity: 1,
    duration: 0.1,
  }, 0.1);

  tl.from('.uf-word-sub', {
    y: 8,
    opacity: 0,
    duration: 0.6,
    stagger: 0.1,
    ease: 'power2.out',
  }, 0.7);

  tl.to('#hero-tagline', {
    opacity: 1,
    duration: 0.8,
    ease: 'power1.out',
  }, 0.9);

  tl.to('#explore-cue', {
    opacity: 1,
    duration: 0.7,
    ease: 'power1.out',
  }, 1.1);

  tl.to('#scroll-hint', {
    opacity: 1,
    duration: 0.7,
    ease: 'power1.out',
  }, 1.3);
}

// ---------------------------------------------------------------------------
// THREE.JS SCENE SETUP
// ---------------------------------------------------------------------------

function setupScene() {
  scene = new THREE.Scene();

  // Camera - perspective, positioned at CAM_START_Z on Z-axis
  camera = new THREE.PerspectiveCamera(
    45,
    window.innerWidth / window.innerHeight,
    0.1,
    5000
  );
  camera.position.set(CAM_START_X, 0, CAM_START_Z);

  // Renderer
  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false, // black background (space)
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setClearColor(0x000000, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const onResize = () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  };
  listen(window, 'resize', onResize);
}

function setupLights() {
  // Sun - directional, positioned to match EARTH_FRAG u_sunDir
  const sun = new THREE.DirectionalLight(0xfff5e0, 1.6);
  sun.position.set(5, 3, 5);
  scene.add(sun);

  // Soft fill from opposite side (moonlight / earthshine)
  const fill = new THREE.DirectionalLight(0x1a3060, 0.3);
  fill.position.set(-5, -2, -3);
  scene.add(fill);

  // Ambient - very dim, space has almost none
  const ambient = new THREE.AmbientLight(0x111830, 0.4);
  scene.add(ambient);
}

async function setupEarth() {
  const loader = new THREE.TextureLoader();

  // Load all textures in parallel
  const [dayTex, nightTex, cloudTex, specTex] = await Promise.all([
    loader.loadAsync(`/textures/earth-day.jpg?v=${TEXTURE_REV}`),
    loader.loadAsync(`/textures/earth-night.jpg?v=${TEXTURE_REV}`),
    loader.loadAsync(`/textures/earth-clouds.png?v=${TEXTURE_REV}`),
    loader.loadAsync(`/textures/earth-specular.jpg?v=${TEXTURE_REV}`),
  ]);

  // sRGB encoding for color textures
  dayTex.colorSpace = THREE.SRGBColorSpace;
  nightTex.colorSpace = THREE.SRGBColorSpace;

  // High-quality texture sampling to avoid aliasing/pixelation on the globe.
  const maxAniso = renderer?.capabilities?.getMaxAnisotropy?.() || 1;
  [dayTex, nightTex, cloudTex, specTex].forEach((t) => {
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.generateMipmaps = true;
    t.anisotropy = Math.min(8, maxAniso);
  });

  // Custom shader material using GLSL from hero-shaders.js
  earthMat = new THREE.ShaderMaterial({
    vertexShader: EARTH_VERT,
    fragmentShader: EARTH_FRAG,
    uniforms: {
      u_dayTex: { value: dayTex },
      u_nightTex: { value: nightTex },
      u_cloudTex: { value: cloudTex },
      u_specTex: { value: specTex },
      u_sunDir: { value: new THREE.Vector3(5, 3, 5).normalize() },
      u_fade: { value: 1 },
    },
    transparent: true,
  });

  const geom = new THREE.SphereGeometry(EARTH_RADIUS, 64, 64);
  earth = new THREE.Mesh(geom, earthMat);
  earth.rotation.y = -0.3; // start slightly rotated so Pacific faces camera
  scene.add(earth);
}

function setupAtmosphere() {
  // Thin transparent shell around Earth for limb-glow effect
  const geom = new THREE.SphereGeometry(ATMOS_RADIUS, 64, 64);
  const mat = new THREE.ShaderMaterial({
    vertexShader: ATMOSPHERE_VERT,
    fragmentShader: ATMOSPHERE_FRAG,
    uniforms: {
      u_glowColor: { value: new THREE.Color(0x3a6fb6) }, // subtler blue
      u_intensity: { value: 0.42 },
      u_power: { value: 4.6 }, // thinner, softer rim
    },
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
    transparent: true,
    depthWrite: false,
  });

  atmosphere = new THREE.Mesh(geom, mat);
  scene.add(atmosphere);
}

function setupStars() {
  // 10,000 stars distributed on a sphere shell (radius 600-900)
  // Using Fibonacci sphere for even distribution
  const positions = new Float32Array(STAR_COUNT * 3);
  const goldenAngle = Math.PI * (3 - Math.sqrt(5)); // ~2.399 rad

  for (let i = 0; i < STAR_COUNT; i += 1) {
    const y = 1 - (i / (STAR_COUNT - 1)) * 2; // -1 to 1
    const radius = Math.sqrt(1 - y * y);
    const theta = goldenAngle * i;
    const r = 600 + Math.random() * 350; // shell radius

    positions[i * 3] = Math.cos(theta) * radius * r;
    positions[i * 3 + 1] = y * r;
    positions[i * 3 + 2] = Math.sin(theta) * radius * r;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));

  const mat = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 0.72,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.96,
  });

  stars = new THREE.Points(geom, mat);
  scene.add(stars);
}

function setupClouds() {
  // Layered cloud shells to create dense volumetric depth in STATE_CLOUDS.
  const shells = [
    { radius: 101, count: 3000, sizeRange: [18, 45], opacityRange: [0.3, 0.7] },
    { radius: 104, count: 5000, sizeRange: [22, 55], opacityRange: [0.2, 0.6] },
    { radius: 108, count: 4000, sizeRange: [28, 70], opacityRange: [0.15, 0.5] },
    { radius: 113, count: 3000, sizeRange: [30, 80], opacityRange: [0.1, 0.4] },
  ];

  cloudSystem = new THREE.Group();
  cloudSystem.name = 'cloudGroup';

  const tex = new THREE.TextureLoader().load('/textures/cloud-particle.png');

  shells.forEach(({ radius, count, sizeRange, opacityRange }) => {
    const positions = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const opacities = new Float32Array(count);

    for (let i = 0; i < count; i += 1) {
      const u = Math.random();
      const v = Math.random();
      const theta = 2 * Math.PI * u;
      const phi = Math.acos(2 * v - 1);
      const r = radius + (Math.random() - 0.5) * 8;

      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta) * 0.55;
      positions[i * 3 + 2] = r * Math.cos(phi);

      const t = Math.random();
      sizes[i] = sizeRange[0] + t * (sizeRange[1] - sizeRange[0]);
      opacities[i] = opacityRange[0] + t * (opacityRange[1] - opacityRange[0]);
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('a_size', new THREE.BufferAttribute(sizes, 1));
    geom.setAttribute('a_opacity', new THREE.BufferAttribute(opacities, 1));

    const mat = new THREE.ShaderMaterial({
      vertexShader: CLOUD_VERT,
      fragmentShader: CLOUD_FRAG,
      uniforms: {
        u_tex: { value: tex },
        u_fade: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
    });

    const points = new THREE.Points(geom, mat);
    cloudSystem.add(points);
  });

  scene.add(cloudSystem);
}

function setCloudFade(value, gsapTarget) {
  if (!cloudSystem?.children?.length) return;
  cloudSystem.children.forEach((points) => {
    if (!points?.material?.uniforms?.u_fade) return;
    if (gsapTarget) {
      gsap.to(points.material.uniforms.u_fade, gsapTarget);
    } else if (typeof value === 'number') {
      points.material.uniforms.u_fade.value = value;
    }
  });
}

// ---------------------------------------------------------------------------
// RENDER LOOP
// ---------------------------------------------------------------------------

function renderLoop() {
  animFrameId = requestAnimationFrame(renderLoop);
  if (!renderer || !scene || !camera) return;

  // Rotate Earth on Y-axis
  if (earth && currentState !== STATES.MAP) {
    earth.rotation.y += EARTH_ROTATE_SPEED;
    atmosphere.rotation.y = earth.rotation.y; // keep in sync
  }

  // Slowly rotate star field (very subtle)
  if (stars) {
    stars.rotation.y += 0.00008;
    stars.rotation.x += 0.00003;
  }

  // Slowly rotate cloud sphere
  if (cloudSystem) {
    cloudSystem.rotation.y += 0.0004;
  }

  renderer.render(scene, camera);
}

function pauseRenderLoop() {
  if (animFrameId) {
    cancelAnimationFrame(animFrameId);
    animFrameId = null;
  }
}

function resumeRenderLoop() {
  if (!animFrameId && currentState !== STATES.MAP && !isMobileFallback) {
    clock = new THREE.Clock();
    renderLoop();
  }
}

// ---------------------------------------------------------------------------
// CANVAS HOVER - pulse ring and crosshair when over globe
// ---------------------------------------------------------------------------

function setupCanvasHover() {
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();

  const onMouseMove = (e) => {
    if (currentState !== STATES.SPACE || !earth) return;

    mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
    mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObject(earth);

    if (hits.length > 0) {
      if (!isGlobeHovered) {
        isGlobeHovered = true;
        canvas.style.cursor = 'crosshair';
        pulseRing.classList.add('uf-pulsing');
        gsap.to(pulseRing, { opacity: 1, duration: 0.3 });
      }
      gsap.to('#explore-cue', { opacity: 0, duration: 0.2, overwrite: 'auto' });
    } else if (isGlobeHovered) {
      isGlobeHovered = false;
      canvas.style.cursor = 'pointer';
      pulseRing.classList.remove('uf-pulsing');
      gsap.to(pulseRing, { opacity: 0, duration: 0.3 });
      gsap.to('#explore-cue', { opacity: 1, duration: 0.3, overwrite: 'auto' });
    } else {
      gsap.to('#explore-cue', { opacity: 1, duration: 0.3, overwrite: 'auto' });
    }
  };

  const onMouseLeave = () => {
    isGlobeHovered = false;
    canvas.style.cursor = 'pointer';
    pulseRing.classList.remove('uf-pulsing');
    gsap.to(pulseRing, { opacity: 0, duration: 0.3 });
    if (currentState === STATES.SPACE) {
      gsap.to('#explore-cue', { opacity: 1, duration: 0.4, overwrite: 'auto' });
    }
  };

  const onClick = (e) => {
    if (currentState !== STATES.SPACE || !earth) return;

    const clickMouse = new THREE.Vector2(
      (e.clientX / window.innerWidth) * 2 - 1,
      -(e.clientY / window.innerHeight) * 2 + 1
    );
    const rc = new THREE.Raycaster();
    rc.setFromCamera(clickMouse, camera);
    const hits = rc.intersectObject(earth);

    if (hits.length > 0) zoomIntoEarth();
  };

  listen(canvas, 'mousemove', onMouseMove);
  listen(canvas, 'mouseleave', onMouseLeave);
  listen(canvas, 'click', onClick);
}

// ---------------------------------------------------------------------------
// STATE TRANSITIONS
// ---------------------------------------------------------------------------

/**
 * zoomIntoEarth()
 * Transition: STATE_SPACE -> STATE_ZOOMING -> STATE_CLOUDS
 */
function zoomIntoEarth() {
  if (currentState !== STATES.SPACE) return;
  currentState = STATES.ZOOMING;
  document.body.classList.add('uf-in-clouds');

  isGlobeHovered = false;
  pulseRing.classList.remove('uf-pulsing');

  const tl = gsap.timeline({
    onComplete: () => {
      currentState = STATES.CLOUDS;
      enterCloudsState();
    },
  });

  // t=0.00 Camera zoom
  tl.to(camera.position, {
    z: CAM_ZOOM_Z,
    duration: 2.4,
    ease: 'power2.inOut',
  }, 0);

  // t=0.00 Slight tilt for drama
  tl.to(camera.rotation, {
    x: 0.08,
    duration: 2.4,
    ease: 'power2.inOut',
  }, 0);

  // t=0.00 Pulse ring out
  tl.to(pulseRing, { opacity: 0, duration: 0.3 }, 0);

  // t=0.00 Hide layout elements during zoom
  tl.to([
    '#word-urban',
    '#word-flow',
    '#hero-tagline',
    '#explore-cue',
    '#scroll-hint',
  ], {
    opacity: 0,
    duration: 0.4,
    ease: 'power2.in',
  }, 0);

  // t=1.20 Atmosphere brightens
  tl.to(atmosphere.material.uniforms.u_intensity, {
    value: 1.05,
    duration: 0.6,
    ease: 'power1.in',
  }, 1.2);

  // t=1.30 Stars fade out
  tl.to(stars.material, {
    opacity: 0,
    duration: 0.6,
    ease: 'power1.in',
  }, 1.3);

  // t=1.40 Earth dissolves
  tl.to(earthMat.uniforms.u_fade, {
    value: 0,
    duration: 0.9,
    ease: 'power1.in',
  }, 1.4);

  // t=1.80 Atmosphere dims
  tl.to(atmosphere.material.uniforms.u_intensity, {
    value: 0,
    duration: 0.5,
    ease: 'power1.out',
  }, 1.8);

  // t=1.90 Clouds fade in
  tl.call(() => {
    setCloudFade(null, {
      value: 1,
      duration: 0.8,
      ease: 'power1.in',
    });
  }, null, 1.9);

  // t=1.90 Cloud atmosphere backdrop in
  tl.to('#cloud-backdrop', {
    opacity: 1,
    duration: 0.8,
    ease: 'power1.in',
  }, 1.9);
}

/**
 * enterCloudsState()
 * Show city popup. Camera settles. Cloud system slowly drifts.
 */
function enterCloudsState() {
  gsap.to(camera.rotation, { x: 0, duration: 1.2, ease: 'power2.out' });

  gsap.to(cityPopup, {
    opacity: 1,
    duration: 0.7,
    ease: 'power2.out',
    onStart() {
      cityPopup.classList.add('uf-active');
    },
  });

  gsap.from('.uf-city-popup-heading', {
    y: 16,
    opacity: 0,
    duration: 0.8,
    ease: 'power2.out',
    delay: 0.1,
  });

  gsap.from('.uf-city-pill', {
    y: 12,
    opacity: 0,
    duration: 0.6,
    stagger: 0.08,
    ease: 'power2.out',
    delay: 0.3,
  });
}

/**
 * onCitySelected(cityId)
 * Transition: STATE_CLOUDS -> STATE_MAP
 */
async function onCitySelected(cityId) {
  if (currentState !== STATES.CLOUDS) return;
  currentState = STATES.MAP;

  const city = CITIES.find((c) => c.id === cityId);
  if (!city) return;

  const tl = gsap.timeline();

  // t=0.00 Popup out
  tl.to(cityPopup, {
    opacity: 0,
    y: -16,
    duration: 0.35,
    ease: 'power2.in',
    onComplete() {
      cityPopup.classList.remove('uf-active');
    },
  }, 0);

  // t=0.30 Canvas fade out
  tl.to(canvas, {
    opacity: 0,
    duration: 0.6,
    ease: 'power1.in',
  }, 0.3);

  // t=0.50 Init map
  tl.call(() => {
    initMapbox(city);
  }, null, 0.5);

  // t=0.60 Pause Three loop (critical for performance)
  tl.call(() => {
    pauseRenderLoop();
  }, null, 0.6);

  // t=1.00 UI in
  mapCityName.textContent = city.label;
  tl.from(['.uf-map-city-name', '.uf-map-legend-label', '.uf-map-back-btn'], {
    opacity: 0,
    y: 20,
    duration: 0.6,
    stagger: 0.1,
    ease: 'power2.out',
  }, 1.0);

  tl.from('.uf-map-legend', {
    opacity: 0,
    x: 20,
    duration: 0.5,
    ease: 'power2.out',
  }, 1.2);
}

/**
 * backToSpace()
 * Transition: STATE_MAP -> STATE_SPACE
 */
function backToSpace() {
  if (currentState !== STATES.MAP) return;

  // Destroy map resources
  if (deckOverlay && mapboxMap) {
    mapboxMap.removeControl(deckOverlay);
    deckOverlay = null;
  }
  if (mapboxMap) {
    mapboxMap.remove();
    mapboxMap = null;
  }

  currentState = STATES.SPACE;
  document.body.classList.remove('uf-in-clouds');

  // Reset Three.js objects
  earth.visible = true;
  earthMat.uniforms.u_fade.value = 1;
  atmosphere.material.uniforms.u_intensity.value = 0.42;
  setCloudFade(0);
  stars.material.opacity = 0.96;
  camera.position.set(CAM_START_X, 0, CAM_START_Z);
  camera.rotation.set(0, 0, 0);
  canvas.style.cursor = 'pointer';

  // Restart render loop
  resumeRenderLoop();

  // Fade back to Earth
  const tl = gsap.timeline();
  tl.set(mapWrap, { opacity: 0 });
  tl.call(() => mapWrap.classList.remove('uf-active'));
  tl.to(canvas, { opacity: 1, duration: 0.8, ease: 'power1.out' }, 0);
  tl.to('#cloud-backdrop', {
    opacity: 0,
    duration: 0.5,
    ease: 'power1.out',
  }, 0);
  tl.to([
    '#word-urban',
    '#word-flow',
    '#hero-tagline',
    '#explore-cue',
    '#scroll-hint',
  ], {
    opacity: 1,
    duration: 0.8,
    ease: 'power2.out',
  }, 0.3);
}

// ---------------------------------------------------------------------------
// MAPBOX + DECK.GL
// ---------------------------------------------------------------------------

/**
 * initMapbox(city)
 * Sets up a Mapbox map with a Deck.gl H3HexagonLayer overlay
 * showing synthetic flood risk data for the selected city.
 */
function initMapbox(city) {
  const token = import.meta?.env?.VITE_MAPBOX_TOKEN;
  if (!token) {
    console.warn('[UrbanFlow] Missing VITE_MAPBOX_TOKEN');
    mapWrap.classList.add('uf-active');
    gsap.to(mapWrap, { opacity: 1, duration: 0.7, ease: 'power1.out' });
    return;
  }

  mapboxgl.accessToken = token;

  mapboxMap = new mapboxgl.Map({
    container: 'mapbox-map',
    style: 'mapbox://styles/mapbox/dark-v11',
    center: city.center,
    zoom: city.zoom,
    pitch: city.pitch,
    bearing: -15,
    antialias: true,
  });

  mapboxMap.on('load', () => {
    const hexData = generateHexData(city.center, 500);

    deckOverlay = new MapboxOverlay({
      layers: [
        new H3HexagonLayer({
          id: 'flood-risk-hex',
          data: hexData,
          getHexagon: (d) => d.h3Index,
          getFillColor: (d) => riskToColor(d.risk),
          getElevation: (d) => d.risk * 180,
          extruded: true,
          wireframe: false,
          elevationScale: 1,
          opacity: 0.82,
          pickable: true,
          autoHighlight: true,
          highlightColor: [255, 255, 255, 60],
        }),
      ],
    });

    mapboxMap.addControl(deckOverlay);

    // Fade in map wrap
    mapWrap.classList.add('uf-active');
    gsap.to(mapWrap, {
      opacity: 1,
      duration: 0.7,
      ease: 'power1.out',
    });
  });
}

/**
 * generateHexData(center, count)
 * Produces synthetic H3 hex indices + risk values around a center point.
 * Resolution 8 gives ~460m hex diameter - good city-block scale.
 */
function generateHexData(center, count = 500) {
  try {
    const centerIndex = latLngToCell(center[1], center[0], 8);
    const ring = gridDisk(centerIndex, 12); // ~500 hexes in radius 12

    return ring.slice(0, count).map((h3Index) => ({
      h3Index,
      risk: Math.random() * 0.6 + (Math.random() > 0.85 ? 0.4 : 0),
    }));
  } catch (error) {
    console.warn('[UrbanFlow] Failed to generate H3 demo cells', error);
    return [];
  }
}

/**
 * riskToColor(risk)
 * Maps a 0-1 risk score to an RGBA color array for Deck.gl.
 */
function riskToColor(risk) {
  if (risk < 0.25) return [26, 100, 255, 180];   // deep blue   - low
  if (risk < 0.5) return [0, 200, 255, 190];     // cyan        - moderate
  if (risk < 0.75) return [255, 200, 0, 200];    // amber       - high
  return [255, 68, 0, 220];                      // orange-red  - critical
}

// ---------------------------------------------------------------------------
// CITY SELECTOR UI
// ---------------------------------------------------------------------------

function setupCitySelector() {
  const pills = document.querySelectorAll('.uf-city-pill');

  pills.forEach((pill) => {
    listen(pill, 'click', () => {
      const cityId = pill.dataset.city;
      pill.style.background = 'rgba(255,255,255,0.35)';
      pill.style.borderColor = 'rgba(255,255,255,0.8)';
      setTimeout(() => onCitySelected(cityId), 180);
    });
  });
}

function setupIntersectionPause() {
  if (!heroSection) return;
  intersectionObserver = new IntersectionObserver(
    ([entry]) => {
      if (currentState === STATES.MAP) return;
      if (entry.isIntersecting) {
        resumeRenderLoop();
      } else {
        pauseRenderLoop();
      }
    },
    { threshold: 0.01 }
  );
  intersectionObserver.observe(heroSection);
}

// ---------------------------------------------------------------------------
// CLEANUP
// ---------------------------------------------------------------------------

/**
 * destroyHero()
 * Call when navigating away from the landing page (SPA cleanup).
 * Disposes all Three.js resources to prevent memory leaks.
 */
export function destroyHero() {
  pauseRenderLoop();
  document.body.classList.remove('uf-in-clouds');

  if (intersectionObserver) {
    intersectionObserver.disconnect();
    intersectionObserver = null;
  }

  cleanupFns.splice(0).forEach((fn) => {
    try {
      fn();
    } catch {
      // ignore cleanup errors
    }
  });

  if (deckOverlay && mapboxMap) {
    mapboxMap.removeControl(deckOverlay);
    deckOverlay = null;
  }
  mapboxMap?.remove();
  mapboxMap = null;

  [earth, atmosphere, cloudSystem, stars].forEach((obj) => {
    if (!obj) return;
    if (obj === cloudSystem && obj.isGroup) {
      obj.children.forEach((child) => {
        child.geometry?.dispose();
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material?.dispose();
      });
    }
    obj.geometry?.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
      else obj.material.dispose();
    }
    scene?.remove(obj);
  });

  renderer?.dispose();

  scene = null;
  camera = null;
  renderer = null;
  clock = null;
  earth = null;
  earthMat = null;
  atmosphere = null;
  cloudSystem = null;
  stars = null;
}
