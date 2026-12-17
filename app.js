// Wojod "digital copy" screen: laptop prototype.
//
// How one frame travels:
//   1. the camera gives a frame;
//   2. a square piece of it, centred on the part the stage shows, is copied
//      small and mirrored to a work canvas (square and unstretched, because
//      that is the picture the model was taught on);
//   3. a segmentation model (MediaPipe's or Longpipe's), running on this
//      device, answers with a MASK: a picture the size of the work canvas,
//      1 where a person is and 0 elsewhere;
//   4. the mask is coarse (256 x 256 from MediaPipe), so its edge is moved
//      onto the nearest edge in the camera picture (the "refine" step);
//   5. WebGL draws the figure. The mask only says WHERE the person is. What is
//      drawn there (lines, dots, digits) comes from the camera picture's own
//      light and dark, which is far finer than the mask: a finger the mask
//      merged with its neighbour still shows, because the picture shows it.
// No frame is stored or sent anywhere. The library and the model file are
// fetched from the internet when the page loads; everything after is local.

const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0";
const MODEL_FILES = "https://storage.googleapis.com/mediapipe-models/image_segmenter";
// Longpipe: a second, newer library whose models read a larger picture. Only
// its model code is loaded, which makes no request of its own (read to check,
// at this version); this page fetches the model file from Longpipe's server.
const LONGPIPE = "https://cdn.jsdelivr.net/npm/longpipe@0.0.29/dist/model.js";
const LONGPIPE_FILES = "https://cdn.longpipe.dev/models/v/0.0.5";

// The models, in the order key M goes through them.
const MODELS = {
  // MediaPipe, 16 MB: it separates hair, skin and clothes from the
  // background. Its first mask is the background, so the person is the rest.
  multiclass: {
    kind: "mediapipe",
    url: `${MODEL_FILES}/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite`,
    firstMaskIsBackground: true,
  },
  // MediaPipe, small and fast. Its one mask is the person.
  selfie: {
    kind: "mediapipe",
    url: `${MODEL_FILES}/selfie_segmenter/float16/latest/selfie_segmenter.tflite`,
    firstMaskIsBackground: false,
  },
  // Longpipe, 14 MB: reads a 640 x 400 picture where MediaPipe's read 256 x 256.
  longpipe: { kind: "longpipe", tier: "large" },
  // Longpipe's largest, 29 MB: 1280 x 768. On the test pictures it was slower
  // and worse than the one above (it left a thumb out and took background for
  // a person), so key M passes it over: it is reached by the address alone.
  "longpipe-xl": { kind: "longpipe", tier: "xl", byAddressOnly: true },
};

// The ways the figure can be drawn (keys 1 to 4).
const LOOKS = ["lines", "dots", "scan", "digits"];
// The characters of the "digits" look, and the size of one in its picture.
const GLYPHS = "01";
const GLYPH_WIDTH = 60;
const GLYPH_HEIGHT = 100;

// The picture MediaPipe's two models read, so a larger mask would add nothing
// to them. Longpipe's models bring their own, larger size.
const MASK_SIZE = 256;
// The refined mask's longer side, in pixels: as fine as a 720-line camera's
// own picture, so a thin part (a finger, the gap beside it) keeps its width.
const REFINED_LONG_SIDE = 720;
// How far the refine step looks around each pixel for a matching colour, as a
// share of the stage's height.
const REFINE_REACH = 0.012;
// How the drawn mask follows a new one. A small change is the model's own
// flicker and is taken in part (MASK_FOLLOW), which steadies the outline. A
// large change is movement and is taken whole: taken in part, a thin part
// that moves (a finger) stays under one half and is not drawn at all.
const MASK_FOLLOW = 0.5;
const MOVEMENT_FROM = 0.15; // a change this small is flicker
const MOVEMENT_TO = 0.4; // a change this large is movement
// A part that moves fast is blurred by the camera and the model loses it for
// a few frames. What was drawn there fades over this long, so the figure
// comes apart and re-forms where it would otherwise blink.
const TRAIL_SECONDS = 0.4;
// The share of the stage a person must cover before the figure is drawn, so a
// speck the model mistakes for a person never lights the screen.
const PRESENT_ABOVE = 0.015;
// The short exposure key E asks the camera for. A camera indoors may expose a
// frame for 1/30 s, and a waved hand crosses several centimetres in that time.
// On Windows a camera only has the halvings of a second (1/64, 1/128, 1/256).
const SHORT_EXPOSURE_SECONDS = 1 / 128;

// Address options: ?look=dots  ?model=longpipe  ?delegate=cpu  ?webgl  ?fps=30
//                  ?fill  ?test=picture.jpg
const options = new URLSearchParams(location.search);
let modelName = Object.hasOwn(MODELS, options.get("model") ?? "") ? options.get("model") : "multiclass";
// Longpipe on WebGL2 even where the browser has WebGPU, to try the path a
// browser without WebGPU would take.
const longpipeOnWebGL = options.has("webgl");
// The outlined figure unless the address names another: it shows a person's
// shape and a few lines of them, not their picture.
let look = LOOKS.includes(options.get("look")) ? LOOKS.indexOf(options.get("look")) : LOOKS.indexOf("lines");
const wantedDelegate = options.get("delegate") === "cpu" ? "CPU" : "GPU";
const wantedRate = Number(options.get("fps")) > 0 ? Number(options.get("fps")) : 60;
// A still picture from this folder instead of the camera, to try the drawing
// on a computer that has no camera. A file name only, never an address.
const testPicture = /^[\w.-]+$/.test(options.get("test") ?? "") ? options.get("test") : null;

const stage = document.getElementById("stage");
const canvas = document.getElementById("view");
const video = document.getElementById("camera");
const statusLine = document.getElementById("status");

if (options.has("fill")) stage.classList.add("fill");

function say(text) {
  statusLine.textContent = text;
}

// A message that stays a few seconds over the running figures.
let noteUntil = 0;
function note(text) {
  noteUntil = performance.now() + 5000;
  say(text);
}

// ---------------------------------------------------------------------------
// Drawing (WebGL2)
// ---------------------------------------------------------------------------

const gl = canvas.getContext("webgl2", {
  alpha: false,
  antialias: false,
  powerPreference: "high-performance",
});
if (!gl) {
  say("This browser has no WebGL2, so the figure cannot be drawn. Use a current Chrome.");
  throw new Error("WebGL2 is unavailable");
}

// In every picture the page keeps (camera frame, masks), the first row is the
// TOP of the picture. vTex and vScreen are the same point for an off-screen
// picture; on the canvas, whose first row is the bottom, vScreen is flipped.
const VERTEX = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vTex;
out vec2 vScreen;  // (0,0) is the canvas's top-left corner
void main() {
  vTex = aPos * 0.5 + 0.5;
  vScreen = vec2(vTex.x, 1.0 - vTex.y);
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

// Moves the mask's edge onto the camera picture's edges. Each pixel takes the
// mask's value from the pixels around it, counting most the ones whose colour
// is like its own: a pixel the colour of the sleeve sides with the sleeve, a
// pixel the colour of the wall with the wall. (A joint bilateral filter.)
const REFINE = `#version 300 es
precision highp float;
uniform sampler2D uMask;   // the model's mask: its square picture, mirrored
uniform sampler2D uVideo;  // the camera frame
uniform vec2 uMaskFit;     // the stage's share of the model's square
uniform vec2 uFit;         // the stage's share of the camera frame; x below 0 mirrors it
uniform vec2 uStep;        // the distance between two looks, as a share of the stage
uniform float uRefine;     // 0 leaves the mask as the model gave it
in vec2 vTex;
out vec4 outColor;
void main() {
  vec2 inMask = (vTex - 0.5) * uMaskFit + 0.5;
  if (uRefine < 0.5) {
    outColor = vec4(textureLod(uMask, inMask, 0.0).r, 0.0, 0.0, 1.0);
    return;
  }
  vec2 inVideo = (vTex - 0.5) * uFit + 0.5;
  vec3 here = textureLod(uVideo, inVideo, 1.0).rgb;
  float total = 0.0;
  float weights = 0.0;
  for (int y = -4; y <= 4; y++) {
    for (int x = -4; x <= 4; x++) {
      vec2 offset = vec2(float(x), float(y)) * uStep;
      vec3 unlike = textureLod(uVideo, inVideo + offset * uFit, 1.0).rgb - here;
      float weight = exp(-float(x * x + y * y) * 0.10) * exp(-dot(unlike, unlike) * 60.0);
      total += weight * textureLod(uMask, inMask + offset * uMaskFit, 0.0).r;
      weights += weight;
    }
  }
  outColor = vec4(total / weights, 0.0, 0.0, 1.0);
}`;

// Keeps, for a moment, where the figure was: each frame the old picture fades
// a little, and the new mask is laid over it. It fades in place: sliding it
// (upward, say) put a haze over a figure that stood still.
const TRAIL = `#version 300 es
precision highp float;
uniform sampler2D uMask;   // the refined mask
uniform sampler2D uBefore; // this picture, one frame ago
uniform float uKeep;       // the share that survives this frame
in vec2 vTex;
out vec4 outColor;
void main() {
  float now = smoothstep(0.42, 0.58, textureLod(uMask, vTex, 0.0).r);
  float before = texture(uBefore, vTex).r * uKeep - 0.004;
  outColor = vec4(max(now, before), 0.0, 0.0, 1.0);
}`;

const FIGURE = `#version 300 es
precision highp float;

uniform sampler2D uVideo;   // the camera frame, with smaller copies of itself
uniform sampler2D uMask;    // the refined mask: the stage's own shape, mirrored
uniform sampler2D uTrail;   // where the figure was a moment ago, fading
uniform sampler2D uGlyphs;  // the characters of the "digits" look, side by side
uniform vec2 uCanvas;       // canvas size in pixels
uniform vec2 uSource;       // camera frame size in pixels
uniform vec2 uFit;          // the stage's share of the camera frame; x below 0 mirrors it
uniform vec2 uMaskTexel;    // one texel of the mask, as a share of it
uniform float uGlyphCount;
uniform float uTime;        // seconds
uniform float uPresence;    // 0 nobody, 1 somebody, eased between
uniform float uTrails;      // 1 draws what a fast-moving part leaves behind
uniform float uInner;       // 1 draws the lines inside the outlined figure
uniform float uCheck;      // 1 shows the camera picture under the outline alone
uniform int uLook;          // 0 lines, 1 dots, 2 scan, 3 digits

in vec2 vScreen;
out vec4 outColor;

const vec3 NIGHT = vec3(0.000, 0.004, 0.012);
const vec3 DEEP = vec3(0.030, 0.085, 0.160);
const vec3 BLUE = vec3(0.050, 0.240, 0.560);
const vec3 DIM = vec3(0.075, 0.320, 0.700);   // the darkest a cell of the figure gets
const vec3 PALE = vec3(0.720, 0.950, 1.000);
const vec3 EDGE = vec3(0.620, 0.900, 1.000);
const vec3 LUMA = vec3(0.299, 0.587, 0.114);

float hash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

vec2 inCamera(vec2 screen) {
  return (screen - 0.5) * uFit + 0.5;
}

// The camera rows the stage shows: a smaller copy of the frame is chosen by it.
float cameraRows() {
  return uSource.y * abs(uFit.y);
}

// A dim room and a bright one should draw the same figure: the frame's average
// light (its smallest copy is that average) is brought to one half.
float lightGain() {
  return 0.5 / max(dot(textureLod(uVideo, vec2(0.5), 16.0).rgb, LUMA), 0.12);
}

// How light the camera picture is at a point of the screen, 0 to 1. "lod"
// picks a smaller, smoother copy of the frame.
float lightAt(vec2 screen, float lod, float gain) {
  return clamp(dot(textureLod(uVideo, inCamera(screen), lod).rgb, LUMA) * gain, 0.0, 1.0);
}

// The camera picture's own light at a point, from the frame at full size.
float lumaAt(vec2 at) {
  return dot(textureLod(uVideo, at, 0.0).rgb, LUMA);
}

// How much of the figure was at a point a moment ago and is not there now:
// what a part that moved away, or that the model lost, leaves behind. The
// threshold keeps a still figure's edge from counting.
float leftBehind(vec2 at, float here) {
  return smoothstep(0.15, 0.60, max(texture(uTrail, at).r - here, 0.0)) * uTrails;
}

// The mask at a point, averaged over five: that rounds the steps its texels
// would otherwise leave in an edge.
float maskAt(vec2 at) {
  vec2 t = uMaskTexel;
  return 0.36 * textureLod(uMask, at, 0.0).r
       + 0.16 * (textureLod(uMask, at + vec2( t.x,  t.y), 0.0).r + textureLod(uMask, at + vec2(-t.x,  t.y), 0.0).r
               + textureLod(uMask, at + vec2( t.x, -t.y), 0.0).r + textureLod(uMask, at + vec2(-t.x, -t.y), 0.0).r);
}

// Whether a whole cell (a dot, a digit) belongs to the person, asked once at
// its centre: the figure's edge is then made of whole cells, and a mask that
// is a few pixels off changes nothing.
float cellIsPerson(vec2 centre) {
  return smoothstep(0.35, 0.60, textureLod(uMask, centre, 1.5).r);
}

float stars(vec2 screen) {
  vec2 grid = screen * vec2(uCanvas.x / uCanvas.y, 1.0) * 28.0;
  vec2 cell = floor(grid);
  float pick = hash(cell);
  if (pick < 0.8) return 0.0;
  vec2 centre = 0.5 + (vec2(hash(cell + 3.1), hash(cell + 8.7)) - 0.5) * 0.7;
  float radius = mix(0.025, 0.065, hash(cell + 5.5));
  float twinkle = 0.55 + 0.45 * sin(uTime * (0.6 + 2.0 * hash(cell + 1.7)) + pick * 50.0);
  return smoothstep(radius, 0.0, distance(fract(grid), centre)) * twinkle;
}

// Each look answers with the light it adds (rgb) and how much of the sky it
// hides (a).

// LINES: a dark blue body with a bright line round it, and on it the places
// where the camera picture changes sharply (a collar, a sleeve, the face),
// found with a Sobel filter. The picture is read as the camera gave it, with
// no gain for a dim room: a gain brings out more lines, and this figure is
// meant to carry few.
vec4 lookLines(vec2 screen, float inside) {
  float scan = 0.88 + 0.12 * sin(screen.y * uCanvas.y * 0.9 - uTime * 3.0);
  float sweepAt = 1.0 - fract(uTime * 0.12);
  float sweep = exp(-pow((screen.y - sweepAt) * 9.0, 2.0));
  vec3 fill = mix(DEEP, vec3(0.060, 0.150, 0.260), screen.y) * scan + vec3(0.04, 0.16, 0.26) * sweep;

  vec2 at = inCamera(screen);
  vec2 px = 1.25 / uSource;
  float tl = lumaAt(at + px * vec2(-1.0, -1.0));
  float tm = lumaAt(at + px * vec2( 0.0, -1.0));
  float tr = lumaAt(at + px * vec2( 1.0, -1.0));
  float ml = lumaAt(at + px * vec2(-1.0,  0.0));
  float mr = lumaAt(at + px * vec2( 1.0,  0.0));
  float bl = lumaAt(at + px * vec2(-1.0,  1.0));
  float bm = lumaAt(at + px * vec2( 0.0,  1.0));
  float br = lumaAt(at + px * vec2( 1.0,  1.0));
  float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
  float gy = (bl + 2.0 * bm + br) - (tl + 2.0 * tm + tr);
  float detail = smoothstep(0.22, 0.60, length(vec2(gx, gy)));

  // What a part leaves behind when it moves away: grains that thin out.
  float grain = hash(floor(gl_FragCoord.xy / 2.0) + floor(uTime * 30.0) * 0.61);
  vec3 light = (fill * 0.93 + vec3(0.30, 0.72, 1.00) * detail * 0.75 * uInner) * inside
             + BLUE * 1.3 * step(1.0 - leftBehind(screen, inside) * 0.3, grain);
  return vec4(light, inside * 0.93);
}

// DOTS: a field of points, each as large as the camera picture is light there.
vec4 lookDots(vec2 screen, float inside, float gain) {
  const float ROWS = 150.0;
  float aspect = uCanvas.x / uCanvas.y;
  vec2 grid = vec2(screen.x * aspect, screen.y) * ROWS;
  float shift = 0.5 * mod(floor(grid.y), 2.0);  // every other row sits half a step across
  grid.x += shift;
  vec2 cell = floor(grid);
  vec2 centre = vec2((cell.x + 0.5 - shift) / aspect, cell.y + 0.5) / ROWS;

  float here = cellIsPerson(centre);
  float gone = leftBehind(centre, here);
  float light = lightAt(centre, log2(max(cameraRows() / ROWS, 1.0)), gain);
  float seed = hash(cell);
  float twinkle = 0.88 + 0.12 * sin(uTime * (1.0 + 3.0 * seed) + seed * 40.0);
  // The smallest dot is still plain to see: black clothes must not vanish.
  float radius = mix(0.24, 0.46, pow(light, 0.85)) * here * twinkle;
  radius = max(radius, gone * 0.20 * (0.5 + seed));
  vec2 loose = (vec2(hash(cell + 2.3), hash(cell + 9.1)) - 0.5) * 0.6 * (1.0 - here);
  float away = distance(fract(grid), vec2(0.5) + loose);
  float pixel = ROWS / uCanvas.y;
  float spot = (1.0 - smoothstep(radius - pixel, radius + pixel, away)) * step(0.02, radius);
  return vec4(mix(DIM, PALE, light * here) * spot, inside * 0.9);
}

// SCAN: level lines, each as thick as the camera picture is light there.
vec4 lookScan(vec2 screen, float inside, float gain) {
  const float ROWS = 120.0;
  float y = screen.y * ROWS;
  vec2 centre = vec2(screen.x, (floor(y) + 0.5) / ROWS);
  float here = smoothstep(0.42, 0.58, maskAt(centre));
  float gone = leftBehind(centre, here);
  float light = lightAt(centre, log2(max(cameraRows() / ROWS, 1.0)), gain);
  float thick = mix(0.12, 0.46, pow(light, 0.9)) * here;
  float grain = hash(vec2(floor(screen.x * uCanvas.x / 6.0), floor(y)) + floor(uTime * 20.0) * 0.37);
  thick = max(thick, 0.09 * step(1.0 - gone * 0.7, grain));
  float pixel = ROWS / uCanvas.y;
  float line = (1.0 - smoothstep(thick - pixel, thick + pixel, abs(fract(y) - 0.5))) * step(0.01, thick);
  return vec4(mix(DIM, PALE, light * here) * line, inside * 0.9);
}

// DIGITS: a grid of characters that keep changing, each as bright as the
// camera picture is light there.
vec4 lookDigits(vec2 screen, float inside, float gain) {
  const float ROWS = 84.0;
  float columns = ROWS * (uCanvas.x / uCanvas.y) * ${(GLYPH_HEIGHT / GLYPH_WIDTH).toFixed(4)};
  vec2 grid = screen * vec2(columns, ROWS);
  vec2 cell = floor(grid);
  vec2 centre = (cell + 0.5) / vec2(columns, ROWS);

  float here = cellIsPerson(centre);
  float gone = leftBehind(centre, here);
  float light = lightAt(centre, log2(max(cameraRows() / ROWS, 1.0)), gain);
  float tick = floor(uTime * (0.3 + 1.5 * hash(cell + 4.7)) + hash(cell + 1.3) * 10.0);
  float pick = floor(hash(cell + tick * 0.37) * uGlyphCount);
  vec2 inCell = fract(grid);
  float lod = max(log2(${GLYPH_HEIGHT.toFixed(1)} * ROWS / uCanvas.y), 0.0);
  float ink = textureLod(uGlyphs, vec2((pick + inCell.x) / uGlyphCount, inCell.y), lod).r;
  float strength = (0.40 + 0.60 * light) * here + gone * 0.45;
  return vec4(mix(DIM, PALE, light * here) * ink * strength, inside * 0.9);
}

void main() {
  vec3 camera = texture(uVideo, inCamera(vScreen)).rgb;
  float mask = maskAt(vScreen);
  float inside = smoothstep(0.42, 0.58, mask);
  float gain = lightGain();

  // The outline: the pixels where the mask crosses one half. Dividing by how
  // fast the mask changes per pixel turns that into a distance in pixels, so
  // the line keeps one width all the way round.
  float slope = max(fwidth(mask), 0.0015);
  float halfLine = uCanvas.y * 0.0016 + 0.6;
  float outline = 1.0 - smoothstep(halfLine - 0.75, halfLine + 0.75, abs(mask - 0.5) / slope);

  vec4 figure;
  float outlined = 0.0;  // the looks made of cells have no line round them
  if (uLook == 1) {
    figure = lookDots(vScreen, inside, gain);
  } else if (uLook == 2) {
    figure = lookScan(vScreen, inside, gain);
  } else if (uLook == 3) {
    figure = lookDigits(vScreen, inside, gain);
  } else {
    figure = lookLines(vScreen, inside);
    outlined = 1.0;
  }

  // The check view (key C) shows the camera picture with the outline alone
  // on it, to see where the outline leaves the person.
  float drawn = uPresence * (1.0 - uCheck);
  vec3 colour = NIGHT + vec3(0.78, 0.86, 1.0) * stars(vScreen);
  colour = mix(colour, camera, uCheck * 0.9);
  colour = colour * (1.0 - figure.a * drawn) + figure.rgb * drawn;
  colour = mix(colour, EDGE, outline * uPresence * max(outlined, uCheck));
  // A grain too small to see, which hides the steps in the fill's shading.
  colour += (hash(gl_FragCoord.xy + fract(uTime)) - 0.5) / 255.0;
  outColor = vec4(colour, 1.0);
}`;

function compile(type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(`Shader did not compile: ${gl.getShaderInfoLog(shader)}`);
  }
  return shader;
}

function link(fragmentSource, uniformNames) {
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`Program did not link: ${gl.getProgramInfoLog(program)}`);
  }
  const uniforms = {};
  for (const name of uniformNames) uniforms[name] = gl.getUniformLocation(program, name);
  return { program, uniforms };
}

function createTexture(minFilter) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return texture;
}

const refine = link(REFINE, ["uMask", "uVideo", "uMaskFit", "uFit", "uStep", "uRefine"]);
const trail = link(TRAIL, ["uMask", "uBefore", "uKeep"]);
const figure = link(FIGURE, [
  "uVideo",
  "uMask",
  "uTrail",
  "uGlyphs",
  "uCanvas",
  "uSource",
  "uFit",
  "uMaskTexel",
  "uGlyphCount",
  "uTime",
  "uPresence",
  "uTrails",
  "uInner",
  "uCheck",
  "uLook",
]);

// One triangle that covers the whole canvas.
gl.bindVertexArray(gl.createVertexArray());
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

// The camera frame, with smaller copies of itself (a mipmap). A smaller copy
// is a smoother one: the looks read the copy that suits their grain. There
// are two: a new frame goes into the one that is not on show, and is shown
// only once the model has answered for it, so the picture and its mask are
// always of one frame (a model that answers late would otherwise lag behind).
function createVideoTexture() {
  const texture = createTexture(gl.LINEAR_MIPMAP_LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
  gl.generateMipmap(gl.TEXTURE_2D);
  return texture;
}
const videoTextures = [createVideoTexture(), createVideoTexture()];
let videoNow = 0; // which of the two is on show

const maskTexture = createTexture(gl.LINEAR);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([0]));

// The characters of the "digits" look, drawn once side by side.
const glyphTexture = createTexture(gl.LINEAR_MIPMAP_LINEAR);
{
  const sheet = document.createElement("canvas");
  sheet.width = GLYPH_WIDTH * GLYPHS.length;
  sheet.height = GLYPH_HEIGHT;
  const pen = sheet.getContext("2d");
  pen.fillStyle = "#000";
  pen.fillRect(0, 0, sheet.width, sheet.height);
  pen.fillStyle = "#fff";
  pen.font = `600 ${Math.round(GLYPH_HEIGHT * 0.78)}px ui-monospace, Consolas, "Courier New", monospace`;
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  [...GLYPHS].forEach((glyph, index) => {
    pen.fillText(glyph, GLYPH_WIDTH * (index + 0.5), GLYPH_HEIGHT * 0.54);
  });
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sheet);
  gl.generateMipmap(gl.TEXTURE_2D);
}

// Off-screen pictures, all of the stage's shape: the refined mask, and the two
// the trail is kept in (each frame reads one and writes the other).
function createTarget(minFilter) {
  return { texture: createTexture(minFilter), framebuffer: gl.createFramebuffer(), width: 0, height: 0 };
}

function sizeTarget(target, width, height) {
  if (target.width === width && target.height === height) return;
  target.width = width;
  target.height = height;
  gl.bindTexture(gl.TEXTURE_2D, target.texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, width, height, 0, gl.RED, gl.UNSIGNED_BYTE, null);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.texture, 0);
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

const refined = createTarget(gl.LINEAR_MIPMAP_LINEAR);
const trails = [createTarget(gl.LINEAR), createTarget(gl.LINEAR)];
let trailNow = 0; // which of the two holds the newest trail

function sizeTargets() {
  const shape = canvas.width / canvas.height;
  const width = shape < 1 ? Math.max(64, Math.round(REFINED_LONG_SIDE * shape)) : REFINED_LONG_SIDE;
  const height = shape < 1 ? REFINED_LONG_SIDE : Math.max(64, Math.round(REFINED_LONG_SIDE / shape));
  sizeTarget(refined, width, height);
  for (const target of trails) sizeTarget(target, width >> 1, height >> 1);
}

function fitCanvas() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(stage.clientWidth * ratio));
  const height = Math.max(1, Math.round(stage.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

// How the camera frame covers the stage: it keeps its shape and what does not
// fit is cropped. Returns the share of the frame's width and height on show.
function coverFit() {
  const stageShape = canvas.width / canvas.height;
  const sourceShape = sourceWidth / sourceHeight;
  if (sourceShape > stageShape) return { x: stageShape / sourceShape, y: 1 };
  return { x: 1, y: sourceShape / stageShape };
}

// ---------------------------------------------------------------------------
// The mask
// ---------------------------------------------------------------------------

// The picture the model reads and the mask it answers with are one size: the
// model's own, set when a model is put to use.
const work = document.createElement("canvas");
const workContext = work.getContext("2d", { alpha: false });
let maskWidth = 0;
let maskHeight = 0;
let steadyMask = new Float32Array(0); // each new mask blended in
let maskBytes = new Uint8Array(0); // the same, as bytes for the texture
let maskFit = { x: 1, y: 1 }; // the stage's share of the model's picture
let maskChanged = false;
let coverage = 0; // the share of the stage the person covers
let presence = 0;

function sizeMask(width, height) {
  maskWidth = width;
  maskHeight = height;
  work.width = width;
  work.height = height;
  steadyMask = new Float32Array(width * height);
  maskBytes = new Uint8Array(width * height);
}

// The model's picture is the smallest piece of the camera frame, of the
// model's own shape (a square for MediaPipe, wider than tall for Longpipe),
// that holds the stage's part, unstretched. Squeezing the stage's tall part
// into the picture would show the model people almost twice as wide as they
// are: tried on hand pictures, it lost half a finger and cut a forearm out of
// the figure. Where the piece reaches past the frame it stays black.
function copyFrameToWork() {
  const fit = coverFit();
  const cropWidth = sourceWidth * fit.x;
  const cropHeight = sourceHeight * fit.y;
  const shape = maskWidth / maskHeight;
  const height = Math.max(cropHeight, cropWidth / shape);
  const width = height * shape;
  maskFit = { x: cropWidth / width, y: cropHeight / height };

  workContext.setTransform(1, 0, 0, 1, 0, 0);
  workContext.fillStyle = "#000";
  workContext.fillRect(0, 0, maskWidth, maskHeight);
  workContext.setTransform(-1, 0, 0, 1, maskWidth, 0); // mirrored: the screen acts as a mirror
  workContext.drawImage(
    source,
    (sourceWidth - width) / 2,
    (sourceHeight - height) / 2,
    width,
    height,
    0,
    0,
    maskWidth,
    maskHeight,
  );
}

// Called by MediaPipe with each frame's answer. The mask is only valid inside
// this call, so it is read here and nothing of it is kept.
function onResult(result) {
  const answer = result.confidenceMasks?.[0];
  if (!answer || answer.width * answer.height !== steadyMask.length) return;
  takeMask(answer.getAsFloat32Array(), 1, MODELS[modelName].firstMaskIsBackground);
}

// Takes a model's answer in. "values" holds, at every "stride"-th place, one
// number for each pixel of the model's picture: 1 where a person is (or where
// the background is, when "background" says so).
function takeMask(values, stride, background) {
  // The stage's columns and rows of the model's picture. Only they, and the
  // few around them the refine step looks at, are read: the rest is never
  // drawn, and with Longpipe's wide picture it is most of the answer.
  const left = Math.max(0, Math.floor((0.5 - maskFit.x / 2) * maskWidth));
  const right = Math.min(maskWidth, Math.ceil((0.5 + maskFit.x / 2) * maskWidth));
  const top = Math.max(0, Math.floor((0.5 - maskFit.y / 2) * maskHeight));
  const bottom = Math.min(maskHeight, Math.ceil((0.5 + maskFit.y / 2) * maskHeight));
  const around = Math.ceil(REFINE_REACH * (bottom - top)) + 2;
  const firstX = Math.max(0, left - around);
  const lastX = Math.min(maskWidth, right + around);
  const firstY = Math.max(0, top - around);
  const lastY = Math.min(maskHeight, bottom + around);
  let onStage = 0;

  for (let y = firstY; y < lastY; y += 1) {
    const counted = y >= top && y < bottom;
    for (let x = firstX; x < lastX; x += 1) {
      const i = y * maskWidth + x;
      const value = values[i * stride];
      const person = background ? 1 - value : value;
      const change = person - steadyMask[i];
      const size = change < 0 ? -change : change;
      const movement =
        size <= MOVEMENT_FROM ? 0 : size >= MOVEMENT_TO ? 1 : (size - MOVEMENT_FROM) / (MOVEMENT_TO - MOVEMENT_FROM);
      const next = steadyMask[i] + change * (MASK_FOLLOW + (1 - MASK_FOLLOW) * movement);
      steadyMask[i] = next;
      maskBytes[i] = next <= 0 ? 0 : next >= 1 ? 255 : next * 255;
      if (counted && x >= left && x < right) onStage += next;
    }
  }
  coverage = onStage / Math.max(1, (right - left) * (bottom - top));
  maskChanged = true;
}

function uploadMask() {
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, maskTexture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, maskWidth, maskHeight, 0, gl.RED, gl.UNSIGNED_BYTE, maskBytes);
}

let refineOn = true;

function refineMask() {
  const fit = coverFit();
  const stepV = REFINE_REACH / 4;
  const stepU = (stepV * canvas.height) / canvas.width;

  gl.useProgram(refine.program);
  gl.bindFramebuffer(gl.FRAMEBUFFER, refined.framebuffer);
  gl.viewport(0, 0, refined.width, refined.height);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, maskTexture);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, videoTextures[videoNow]);
  gl.uniform1i(refine.uniforms.uMask, 0);
  gl.uniform1i(refine.uniforms.uVideo, 1);
  gl.uniform2f(refine.uniforms.uMaskFit, maskFit.x, maskFit.y);
  gl.uniform2f(refine.uniforms.uFit, -fit.x, fit.y); // minus: mirrored, like the mask
  gl.uniform2f(refine.uniforms.uStep, stepU, stepV);
  gl.uniform1f(refine.uniforms.uRefine, refineOn ? 1 : 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  // Smaller copies of the refined mask: the cells and the trail read them.
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, refined.texture);
  gl.generateMipmap(gl.TEXTURE_2D);
}

// Run every drawn frame, whether or not the mask changed: the trail fades by
// the clock, not by the model's pace.
function updateTrail(elapsed) {
  const before = trails[trailNow];
  const after = trails[1 - trailNow];
  gl.useProgram(trail.program);
  gl.bindFramebuffer(gl.FRAMEBUFFER, after.framebuffer);
  gl.viewport(0, 0, after.width, after.height);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, refined.texture);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, before.texture);
  gl.uniform1i(trail.uniforms.uMask, 0);
  gl.uniform1i(trail.uniforms.uBefore, 1);
  gl.uniform1f(trail.uniforms.uKeep, Math.exp(-elapsed / TRAIL_SECONDS));
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  trailNow = 1 - trailNow;
}

// ---------------------------------------------------------------------------
// The camera and the models
// ---------------------------------------------------------------------------

let source = null; // the <video>, or the test picture
let sourceWidth = 1;
let sourceHeight = 1;
let track = null; // the camera's video track
let cameraRate = 0; // the frames a second the camera agreed to
let shortExposure = false;
let vision = null; // MediaPipe's library and its files, once fetched
let longpipe = null; // Longpipe's library, once fetched
const models = {}; // the models made so far, by name
const unusable = new Set(); // the names of those that did not start on this computer
let model = null; // the one in use
let delegate = wantedDelegate;
let stopped = false;

function cameraProblem(error) {
  if (error.name === "NotAllowedError") {
    return "The camera is blocked for this page. Allow it from the icon in the address bar, then reload.";
  }
  if (error.name === "NotFoundError") return "No camera was found on this computer.";
  if (error.name === "NotReadableError") {
    return "The camera is in use by another program. Close it there, then reload.";
  }
  return `The camera did not open: ${error.message}`;
}

async function openSource() {
  if (testPicture) {
    const picture = new Image();
    picture.src = testPicture;
    await picture.decode();
    sourceWidth = picture.naturalWidth;
    sourceHeight = picture.naturalHeight;
    source = picture;
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("This page has no camera access here. Open it at an https address or at http://localhost:4310, not as a file.");
  }
  let stream;
  try {
    // 60 frames a second where the camera has it at this size: a camera cannot
    // expose a frame for longer than the frame lasts, so a faster camera
    // blurs a moving hand less.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: wantedRate },
      },
    });
  } catch (error) {
    throw new Error(cameraProblem(error), { cause: error });
  }
  track = stream.getVideoTracks()[0] ?? null;
  cameraRate = Math.round(track?.getSettings?.().frameRate ?? 0);
  video.srcObject = stream;
  await video.play();
  source = video;
  window.addEventListener("pagehide", () => {
    // The camera keeps an exposure a page set: hand it back before leaving.
    if (shortExposure) track?.applyConstraints({ advanced: [{ exposureMode: "continuous" }] }).catch(() => {});
    for (const each of stream.getTracks()) each.stop();
  });
}

// Key E: asks the camera for a short exposure, and for its own choice again.
// Not every camera lets a page do this; the answer is said on the status line.
async function switchExposure() {
  if (!track) return note("A still picture has no exposure to set.");
  const able = track.getCapabilities?.() ?? {};
  if (!able.exposureMode?.includes("manual") || !able.exposureTime) {
    return note("This camera does not let a page set its exposure.");
  }
  try {
    if (shortExposure) {
      await track.applyConstraints({ advanced: [{ exposureMode: "continuous" }] });
      shortExposure = false;
      return note("Exposure: the camera chooses again.");
    }
    // The camera counts exposure in units of 100 microseconds. The mode and
    // the time are asked for one after the other: asked together, Chrome may
    // set only the first.
    const wanted = SHORT_EXPOSURE_SECONDS * 10000;
    const time = Math.min(able.exposureTime.max, Math.max(able.exposureTime.min, wanted));
    await track.applyConstraints({ advanced: [{ exposureMode: "manual" }] });
    shortExposure = true;
    await track.applyConstraints({ advanced: [{ exposureTime: time }] });
    const got = track.getSettings().exposureTime ?? time;
    return note(`Exposure: 1/${Math.round(10000 / got)} s. The picture is darker; press E for the camera's own choice.`);
  } catch (error) {
    console.error(error);
    return note(`The camera refused the exposure: ${error.message}`);
  }
}

// A model, whichever library it comes from, is kept as: the size of the
// picture it reads, what it runs on, and "ask", which is given that picture.
// MediaPipe answers inside the call (through onResult). Longpipe answers
// later: its "ask" gives back a promise of the numbers.

async function createMediaPipe(name) {
  if (!vision) {
    const library = await import(`${MEDIAPIPE}/vision_bundle.mjs`);
    vision = { library, files: await library.FilesetResolver.forVisionTasks(`${MEDIAPIPE}/wasm`) };
  }
  const create = (useDelegate) =>
    vision.library.ImageSegmenter.createFromOptions(vision.files, {
      baseOptions: { modelAssetPath: MODELS[name].url, delegate: useDelegate },
      runningMode: "VIDEO",
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
  let segmenter;
  try {
    segmenter = await create(delegate);
  } catch (error) {
    if (delegate !== "GPU") throw error;
    console.warn("The model did not start on the graphics chip; using the processor.", error);
    delegate = "CPU";
    segmenter = await create("CPU");
  }
  return {
    width: MASK_SIZE,
    height: MASK_SIZE,
    runsOn: delegate,
    ask(picture, now) {
      segmenter.segmentForVideo(picture, now, onResult);
      return null;
    },
  };
}

// The model file in half precision where the graphics chip computes in it
// (half the download); the full one otherwise, or when the half one is absent.
async function longpipeFile(tier, dtype) {
  const names = dtype === "f16" ? [`model_${tier}.f16.bin`, `model_${tier}.bin`] : [`model_${tier}.bin`];
  for (const name of names) {
    const answer = await fetch(`${LONGPIPE_FILES}/${name}`);
    if (answer.ok) return answer.arrayBuffer();
  }
  throw new Error(`Longpipe's "${tier}" model file was not found`);
}

// Longpipe's models run on the graphics chip only: through WebGPU where the
// browser has it, through WebGL2 otherwise (or when the address says ?webgl).
async function createLongpipe(name) {
  longpipe ??= await import(LONGPIPE);
  const { tier } = MODELS[name];
  const plan = longpipe.TIER_CONFIG[tier];
  const { w: width, h: height } = plan.canvasRes;
  // The library wants a canvas of its own; nothing is ever shown on it.
  const surface = new OffscreenCanvas(width, height);
  let backend;
  let runsOn;
  if (!longpipeOnWebGL && (await longpipe.WebGPUBackend.isAvailable())) {
    const dtype = (await longpipe.WebGPUBackend.hasF16Support()) ? "f16" : "f32";
    backend = await longpipe.WebGPUBackend.create({ canvas: surface, dtype });
    runsOn = "WebGPU";
  } else {
    backend = await longpipe.WebGLBackend.create({ canvas: surface, dtype: "f32" });
    runsOn = "WebGL2";
  }
  const weights = longpipe.loadWeightsFromBinary(await longpipeFile(tier, backend.dtype));
  const input = backend.ops.Input(height, width);
  const network = new longpipe.TierModel(backend, input.output, weights.base, weights.wrapper, plan.wrapper, plan.base);
  return {
    width,
    height,
    runsOn,
    // Answers with four numbers for each pixel; the first is the person.
    async ask(picture) {
      const frame = await createImageBitmap(picture);
      try {
        input.setSource(frame);
        input.run();
        network.run();
        return await backend.readback(network.output);
      } finally {
        frame.close();
      }
    },
  };
}

function createModel(name) {
  return MODELS[name].kind === "longpipe" ? createLongpipe(name) : createMediaPipe(name);
}

function useModel(name) {
  modelName = name;
  model = models[name];
  sizeMask(model.width, model.height);
  modelMs = 0;
  stepsOnModel = 0;
}

async function loadModel() {
  models[modelName] = await createModel(modelName);
  useModel(modelName);
}

let switching = false;

// Key M: the next model, fetched the first time it is asked for. One that
// does not start on this computer is passed over from then on.
async function switchModel() {
  if (switching || !running) return;
  switching = true;
  const names = Object.keys(MODELS).filter((name) => !MODELS[name].byAddressOnly);
  let next = modelName;
  for (let tries = 0; tries < names.length; tries += 1) {
    next = names[(names.indexOf(next) + 1) % names.length];
    if (!unusable.has(next)) break;
  }
  if (next !== modelName && !unusable.has(next)) {
    try {
      if (!models[next]) {
        say(`Loading the ${next} model…`);
        models[next] = await createModel(next);
      }
      useModel(next);
    } catch (error) {
      unusable.add(next);
      console.error(error);
      note(`The ${next} model did not start here: ${error.message}`);
    }
  }
  switching = false;
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

let lastVideoTime = -1;
let lastStillStep = 0;
let modelMs = 0;
let stepsOnModel = 0;
let busy = false; // a model that answers later has a frame and has not answered yet

function stop(error) {
  stopped = true;
  console.error(error);
  const advice =
    MODELS[modelName].kind === "longpipe"
      ? `Reload without ?model=${modelName}`
      : "Reload, or add ?delegate=cpu to the address";
  say(`The model stopped: ${error.message}. ${advice}.`);
}

// The model has answered for the frame it was given: that frame goes on show.
function answered(started) {
  videoNow = 1 - videoNow;
  const took = performance.now() - started;
  // A model's first frame also prepares the graphics chip and takes seconds: left out.
  if (stepsOnModel > 0) modelMs = modelMs === 0 ? took : modelMs + (took - modelMs) * 0.1;
  stepsOnModel += 1;
  framesSinceReport += 1;
}

// Gives the newest camera frame to the model, once per frame.
function step(now) {
  if (busy) return;
  if (source === video) {
    if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    sourceWidth = video.videoWidth;
    sourceHeight = video.videoHeight;
  } else {
    if (now - lastStillStep < 33) return;
    lastStillStep = now;
  }

  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, videoTextures[1 - videoNow]); // the one not on show
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  gl.generateMipmap(gl.TEXTURE_2D);

  const asked = model;
  const started = performance.now();
  let later;
  try {
    copyFrameToWork();
    later = asked.ask(work, now);
  } catch (error) {
    stop(error);
    return;
  }
  if (!later) {
    answered(started);
    return;
  }
  busy = true;
  later
    .then((values) => {
      if (model !== asked || stopped) return; // another model was chosen meanwhile
      takeMask(values, Math.round(values.length / (maskWidth * maskHeight)), false);
      answered(started);
    })
    .catch(stop)
    .finally(() => {
      busy = false;
    });
}

// Whether each look draws what a moving part leaves behind; key T switches the
// one on screen. The outlined figure starts without, as it was drawn before
// the trails existed.
const trailsOn = LOOKS.map((name) => name !== "lines");
// The lines inside the outlined figure; key D leaves the shape alone.
let innerOn = !options.has("shape");
let checkOn = false;

function draw(seconds) {
  const fit = coverFit();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.useProgram(figure.program);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, videoTextures[videoNow]);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, refined.texture);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, trails[trailNow].texture);
  gl.activeTexture(gl.TEXTURE3);
  gl.bindTexture(gl.TEXTURE_2D, glyphTexture);
  gl.uniform1i(figure.uniforms.uVideo, 0);
  gl.uniform1i(figure.uniforms.uMask, 1);
  gl.uniform1i(figure.uniforms.uTrail, 2);
  gl.uniform1i(figure.uniforms.uGlyphs, 3);
  gl.uniform2f(figure.uniforms.uCanvas, canvas.width, canvas.height);
  gl.uniform2f(figure.uniforms.uSource, sourceWidth, sourceHeight);
  gl.uniform2f(figure.uniforms.uFit, -fit.x, fit.y); // minus: mirrored, like the mask
  gl.uniform2f(figure.uniforms.uMaskTexel, 1 / refined.width, 1 / refined.height);
  gl.uniform1f(figure.uniforms.uGlyphCount, GLYPHS.length);
  gl.uniform1f(figure.uniforms.uTime, seconds);
  gl.uniform1f(figure.uniforms.uPresence, presence);
  gl.uniform1f(figure.uniforms.uTrails, trailsOn[look] ? 1 : 0);
  gl.uniform1f(figure.uniforms.uInner, innerOn ? 1 : 0);
  gl.uniform1f(figure.uniforms.uCheck, checkOn ? 1 : 0);
  gl.uniform1i(figure.uniforms.uLook, look);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

let running = false;
let framesSinceReport = 0;
let reportedAt = performance.now();

function report(now) {
  if (!running || stopped || switching || now - reportedAt < 500) return;
  const rate = Math.round((framesSinceReport * 1000) / (now - reportedAt));
  framesSinceReport = 0;
  reportedAt = now;
  if (now < noteUntil) return;
  const from = testPicture ? "picture" : "camera";
  say(
    `${rate} frames/s · model ${modelMs.toFixed(0)} ms · person covers ${Math.round(coverage * 100)}% · ` +
      `${from} ${sourceWidth}×${sourceHeight}${cameraRate ? ` at ${cameraRate}/s` : ""} · ${modelName} · ${model.runsOn} · ` +
      `${LOOKS[look]}${LOOKS[look] === "lines" && !innerOn ? " · shape alone" : ""}` +
      `${refineOn ? "" : " · edges as the model gave them"}${shortExposure ? " · short exposure" : ""}`,
  );
}

let previous = performance.now();

function frame(now) {
  const elapsed = Math.min(0.1, (now - previous) / 1000);
  previous = now;

  fitCanvas();
  sizeTargets();
  if (running && !stopped) step(now);
  presence += ((coverage > PRESENT_ABOVE ? 1 : 0) - presence) * (1 - Math.exp(-elapsed / 0.25));
  if (maskChanged) {
    uploadMask();
    refineMask();
    maskChanged = false;
  }
  updateTrail(elapsed);
  draw(now / 1000);
  report(now);
  requestAnimationFrame(frame);
}

// Keys: 1 to 4 the looks, D the inside lines, F full screen, T trails, C check
// view, M the next model, R edge refining, E exposure, I the status line.
window.addEventListener("keydown", (event) => {
  const key = event.key.toLowerCase();
  if (key >= "1" && key <= String(LOOKS.length)) {
    look = Number(key) - 1;
  } else if (key === "f") {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  } else if (key === "t") {
    trailsOn[look] = !trailsOn[look];
  } else if (key === "d") {
    innerOn = !innerOn;
  } else if (key === "c") {
    checkOn = !checkOn;
  } else if (key === "m") {
    switchModel();
  } else if (key === "r") {
    refineOn = !refineOn;
  } else if (key === "e") {
    switchExposure();
  } else if (key === "i") {
    statusLine.hidden = !statusLine.hidden;
  }
});

requestAnimationFrame(frame);

say("Loading the model and opening the camera…");
const [modelOutcome, sourceOutcome] = await Promise.allSettled([loadModel(), openSource()]);
if (sourceOutcome.status === "rejected") {
  console.error(sourceOutcome.reason);
  say(sourceOutcome.reason.message);
} else if (modelOutcome.status === "rejected") {
  console.error(modelOutcome.reason);
  say(`The model did not load (it needs the internet): ${modelOutcome.reason.message}`);
} else {
  reportedAt = performance.now();
  running = true;
}
