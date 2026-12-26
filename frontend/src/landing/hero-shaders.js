// hero-shaders.js
// All GLSL source as exported JS string constants.

// -- Atmosphere glow ---------------------------------------------------------
// Renders on a sphere slightly larger than Earth (radius 103 vs Earth's 100).
// Produces a blue limb-glow effect using Fresnel approximation.
// The glow is brightest at the edges (where view ray is tangent to sphere).

export const ATMOSPHERE_VERT = /* glsl */`
  varying vec3 vNormal;
  varying vec3 vViewDir;

  void main() {
    vNormal = normalize(normalMatrix * normal);
    vec4 worldPos = modelViewMatrix * vec4(position, 1.0);
    vViewDir = normalize(-worldPos.xyz);
    gl_Position = projectionMatrix * worldPos;
  }
`;

export const ATMOSPHERE_FRAG = /* glsl */`
  varying vec3 vNormal;
  varying vec3 vViewDir;

  uniform vec3  u_glowColor;   // atmosphere tint
  uniform float u_intensity;   // overall brightness
  uniform float u_power;       // Fresnel sharpness (higher = thinner rim)

  void main() {
    // Fresnel: dot(N, V) is 0 at silhouette edge, 1 at center
    float fresnel = 1.0 - max(dot(vNormal, vViewDir), 0.0);
    float alpha   = pow(fresnel, u_power) * u_intensity;
    gl_FragColor  = vec4(u_glowColor, alpha);
  }
`;

// -- Cloud particles ---------------------------------------------------------
// Points rendered at radius ~103-108 (just above atmosphere).
// Each point is a soft white disc. Fades at the poles.
// Used in STATE_CLOUDS to fill the screen with volumetric cloud feel.

export const CLOUD_VERT = /* glsl */`
  attribute float a_size;      // per-particle size variation
  attribute float a_opacity;   // per-particle opacity variation
  varying   float v_opacity;

  void main() {
    v_opacity = a_opacity;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = a_size * (300.0 / -mvPos.z);  // perspective scale
    gl_Position  = projectionMatrix * mvPos;
  }
`;

export const CLOUD_FRAG = /* glsl */`
  uniform sampler2D u_tex;     // cloud-particle.png (soft radial gradient)
  uniform float     u_fade;    // 0->1 fade-in during STATE_ZOOMING
  varying float     v_opacity;

  void main() {
    vec4 tex = texture2D(u_tex, gl_PointCoord);
    float alpha = tex.a * v_opacity * u_fade;
    gl_FragColor = vec4(1.0, 1.0, 1.0, alpha);  // white particles
  }
`;

// -- Night-side darkening (second pass on Earth mesh) ------------------------
// Multiplies Earth texture with darkness on the anti-sun side.
// Blends in a night-lights texture at the dark/light terminator.

export const EARTH_VERT = /* glsl */`
  varying vec3 vNormal;
  varying vec2 vUv;

  void main() {
    vNormal = normalize(normalMatrix * normal);
    vUv     = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

export const EARTH_FRAG = /* glsl */`
  uniform sampler2D u_dayTex;
  uniform sampler2D u_nightTex;
  uniform sampler2D u_cloudTex;
  uniform sampler2D u_specTex;
  uniform vec3      u_sunDir;   // direction toward sun (in view space)
  uniform float     u_fade;     // dissolve factor for zoom transition

  varying vec3 vNormal;
  varying vec2 vUv;

  void main() {
    float NdotL     = dot(vNormal, normalize(u_sunDir));
    float dayMix    = smoothstep(-0.2, 0.4, NdotL);   // soft terminator

    vec4 dayColor   = texture2D(u_dayTex,   vUv);
    vec4 nightColor = texture2D(u_nightTex, vUv);
    vec4 cloudAlpha = texture2D(u_cloudTex, vUv);
    vec4 specColor  = texture2D(u_specTex,  vUv);

    // Blend day/night
    vec3 earth = mix(nightColor.rgb * 0.6, dayColor.rgb, dayMix);

    // Overlay clouds on day side
    float cloudMask = cloudAlpha.a;
    float cloud  = smoothstep(0.2, 0.9, cloudMask) * 0.2;
    vec3 withCloud = mix(earth, vec3(1.0), cloud * dayMix);

    // Specular highlight (ocean glint)
    float spec  = pow(max(NdotL, 0.0), 18.0) * specColor.r * 0.5;
    vec3 final  = withCloud + vec3(spec * 0.8, spec * 0.9, spec);

    gl_FragColor = vec4(final, u_fade);
  }
`;
