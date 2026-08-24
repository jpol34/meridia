// Ported verbatim from the PoC's particles.html <script type="module"> GLSL strings -- additive
// white-on-black glow with a birth-flash pop-then-settle, matching Shimryn's server-side visual
// language (reimplemented independently here, no cross-language code path exists).

export const vertexShader = `
  attribute vec3 aColor;
  attribute float aSize;
  attribute float aBorn;
  uniform float uTime;
  varying vec3 vColor;
  varying float vAge;
  void main() {
    vColor = aColor;
    vAge = uTime - aBorn;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    // Birth flash: pop to ~2.5x size at write, settle to steady-state over ~1.2s.
    float flash = 1.0 + 1.5 * exp(-vAge * 3.0);
    gl_PointSize = aSize * flash * (300.0 / -mv.z);
    gl_Position = projectionMatrix * mv;
  }
`

export const fragmentShader = `
  varying vec3 vColor;
  varying float vAge;
  void main() {
    vec2 d = gl_PointCoord - vec2(0.5);
    float r = length(d);
    if (r > 0.5) discard;
    float soft = smoothstep(0.5, 0.0, r);
    float flashBrightness = 1.0 + 2.0 * exp(-vAge * 3.0);
    gl_FragColor = vec4(vColor * soft * flashBrightness, 1.0);
  }
`
