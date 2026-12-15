/**
 * OpenRig2D WebGL2 Real-Time Puppet Engine (GNU GPL v3 · Zero Dependencies)
 *
 * Exact mathematical twin of openrig2d/runtime_eval.py:
 *   - Multi-axis tensor-product keyform interpolation
 *   - Bottom-up hierarchical Rotation & Bilinear Warp Deformer evaluation
 *   - Dedicated offscreen Mask FBO for portable WebGL2 clipping masks
 *   - Normal / Multiply / Add blend modes
 *   - Critically-damped anti-jitter pendulum physics (60fps+)
 *   - Expressions (Add / Overwrite / Multiply) & Motions (webcam-safe Idle_BreathBlink)
 */

const VS_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
uniform vec4 u_view; // cx, cy, half_w, half_h
out vec2 v_uv;
void main() {
  float x = (a_pos.x - u_view.x) / u_view.z;
  float y = -(a_pos.y - u_view.y) / u_view.w;
  gl_Position = vec4(x, y, 0.0, 1.0);
  v_uv = a_uv;
}`;

const FS_BASE = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform float u_opacity;
uniform int u_mode; // 0=normal, 1=multiply, 2=add
in vec2 v_uv;
out vec4 fragColor;
void main() {
  vec4 tex = texture(u_tex, v_uv);
  float a = tex.a * u_opacity;
  if (a < 0.002) discard;
  if (u_mode == 1) {
    fragColor = vec4(mix(vec3(1.0), tex.rgb, a), 1.0);
  } else if (u_mode == 2) {
    fragColor = vec4(tex.rgb * a, 0.0);
  } else {
    fragColor = vec4(tex.rgb, a);
  }
}`;

const FS_MASKED = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform sampler2D u_mask;
uniform vec2 u_res;
uniform float u_opacity;
uniform int u_mode;
in vec2 v_uv;
out vec4 fragColor;
void main() {
  vec4 tex = texture(u_tex, v_uv);
  float ma = texture(u_mask, gl_FragCoord.xy / u_res).a;
  float a = tex.a * u_opacity * ma;
  if (a < 0.002) discard;
  if (u_mode == 1) {
    fragColor = vec4(mix(vec3(1.0), tex.rgb, a), 1.0);
  } else if (u_mode == 2) {
    fragColor = vec4(tex.rgb * a, 0.0);
  } else {
    fragColor = vec4(tex.rgb, a);
  }
}`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(sh) || 'Shader compile error');
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || 'Program link error');
  }
  return prog;
}

function axisBracket(keys, val) {
  const n = keys.length;
  if (n <= 1 || val <= keys[0]) return [0, 0, 0.0];
  if (val >= keys[n - 1]) return [n - 1, n - 1, 0.0];
  for (let i = 0; i < n - 1; i++) {
    const k0 = keys[i], k1 = keys[i + 1];
    if (val <= k1) {
      return [i, i + 1, (val - k0) / Math.max(k1 - k0, 1e-8)];
    }
  }
  return [n - 1, n - 1, 0.0];
}

function keyformWeights(axes, params) {
  if (!axes || axes.length === 0) return [[0, 1.0]];
  let combos = [[0, 1.0]];
  for (const ax of axes) {
    const keys = ax.keys;
    const stride = keys.length;
    const val = params[ax.param] ?? 0.0;
    const [i0, i1, t] = axisBracket(keys, val);
    const nxt = [];
    if (i0 === i1 || t <= 1e-6) {
      for (const [idx, w] of combos) nxt.push([idx * stride + i0, w]);
    } else if (t >= 1.0 - 1e-6) {
      for (const [idx, w] of combos) nxt.push([idx * stride + i1, w]);
    } else {
      const w0 = 1.0 - t;
      for (const [idx, w] of combos) {
        nxt.push([idx * stride + i0, w * w0]);
        nxt.push([idx * stride + i1, w * t]);
      }
    }
    combos = nxt;
  }
  return combos;
}

export class OpenRig2DPlayer {
  constructor(canvas, { transparent = false, preserveDrawingBuffer = false, fixedSize = null, cropRect = null } = {}) {
    this.canvas = canvas;
    this.transparent = transparent;
    this.fixedSize = fixedSize;
    this.cropRect = cropRect;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      premultipliedAlpha: false,
      preserveDrawingBuffer,
    });
    if (!gl) throw new Error('WebGL2 is required to run OpenRig2D Player');
    this.gl = gl;

    this.progBase = linkProgram(gl, VS_SRC, FS_BASE);
    this.progMasked = linkProgram(gl, VS_SRC, FS_MASKED);
    this.vbo = gl.createBuffer();
    this.ibo = gl.createBuffer();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 8);
    gl.bindVertexArray(null);

    this.maskFbo = null;
    this.maskTex = null;
    this.maskW = 0;
    this.maskH = 0;

    this.model = null;
    this.atlasTex = null;
    this.paramSpecs = new Map();
    this.params = {};
    this.baseParams = {};
    this.deformers = new Map();
    this.meshes = [];
    this.physState = new Map();
    this.activeExpressions = new Map(); // name -> weight
    this.activeMotion = 'Idle_BreathBlink';
    this.motionTime = 0;
    this.motionLoop = true;
    this.manualParams = new Set(); // tracks sliders actively touched by the user

    // Hybrid Start-End Frame Transition Clips (GPU WebP Sprite Sheets)
    this.transitionClips = new Map(); // name -> { ...meta, tex: WebGLTexture }
    this.activeTransition = null;     // { clip, reverse, elapsed, duration, targetParam, targetVal }
    this._quadInterleaved = new Float32Array(16);
    this._quadIndices = new Uint32Array([0, 1, 2, 0, 2, 3]);

    this.camera = { panX: 0, panY: 0, zoom: 1.0 };
    this._maskIds = new Set();
  }

  _ensureMaskFbo(w, h) {
    if (this.maskFbo && this.maskW === w && this.maskH === h) return;
    const gl = this.gl;
    if (this.maskTex) gl.deleteTexture(this.maskTex);
    if (this.maskFbo) gl.deleteFramebuffer(this.maskFbo);
    this.maskTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.maskFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.maskFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.maskTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.maskW = w;
    this.maskH = h;
  }

  async load(puppetUrl) {
    const resp = await fetch(puppetUrl);
    if (!resp.ok) throw new Error(`Failed to fetch ${puppetUrl}: HTTP ${resp.status}`);
    const data = await resp.json();
    this.model = data;

    const baseDir = puppetUrl.substring(0, puppetUrl.lastIndexOf('/') + 1);
    const atlasUrl = baseDir + data.atlases[0];
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.crossOrigin = 'anonymous';
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error(`Failed to load atlas: ${atlasUrl}`));
      el.src = atlasUrl;
    });

    const gl = this.gl;
    if (this.atlasTex) gl.deleteTexture(this.atlasTex);
    this.atlasTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.paramSpecs.clear();
    this.params = {};
    this.baseParams = {};
    for (const p of data.parameters) {
      this.paramSpecs.set(p.id, p);
      this.params[p.id] = p.default;
      this.baseParams[p.id] = p.default;
    }

    this.deformers.clear();
    for (const d of data.deformers) {
      const rec = { ...d };
      if (d.type === 'warp') {
        rec._kfs = d.keyforms.map((kf) => new Float32Array(kf));
        rec._gridBuf = new Float32Array(rec._kfs[0].length);
      }
      this.deformers.set(d.id, rec);
    }

    this._maskIds.clear();
    this.meshes = data.meshes.map((m) => {
      if (m.clip_mask) this._maskIds.add(m.clip_mask);
      const posRest = new Float32Array(m.positions_local);
      const uvs = new Float32Array(m.uvs);
      const indices = new Uint32Array(m.indices);
      const kfPos = (m.keyforms || []).map((kf) => (kf.positions ? new Float32Array(kf.positions) : null));
      const kfOp = (m.keyforms || []).map((kf) => kf.opacity ?? m.opacity_default ?? 1.0);
      return {
        ...m,
        _posRest: posRest,
        _uvs: uvs,
        _indices: indices,
        _kfPos: kfPos,
        _kfOp: kfOp,
        _skinIdx: m.skin_indices ? new Int16Array(m.skin_indices) : null,
        _skinW: m.skin_weights ? new Float32Array(m.skin_weights) : null,
        _workPos: new Float32Array(posRest.length),
        _interleaved: new Float32Array((posRest.length / 2) * 4),
      };
    });
    this.meshes.sort((a, b) => a.draw_order - b.draw_order || a.id.localeCompare(b.id));

    this.physState.clear();
    for (const ch of data.physics || []) {
      this.physState.set(ch.id, [0, 0, 0]);
    }
    this.activeExpressions.clear();
    this.activeMotion = data.motions?.Idle_BreathBlink ? 'Idle_BreathBlink' : null;
    this.motionTime = 0;

    // Preload any registered Hybrid Start-End Transition WebP Sprite Sheets onto GPU
    for (const tc of this.transitionClips.values()) {
      if (tc.tex) gl.deleteTexture(tc.tex);
    }
    this.transitionClips.clear();
    this.activeTransition = null;
    for (const [tname, tmeta] of Object.entries(data.transitions || {})) {
      try {
        const tUrl = baseDir + tmeta.atlas;
        const tImg = await new Promise((resolve, reject) => {
          const el = new Image();
          el.crossOrigin = 'anonymous';
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error(`Failed to load transition sheet: ${tUrl}`));
          el.src = tUrl;
        });
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tImg);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        this.transitionClips.set(tname, { ...tmeta, tex });
      } catch (e) {
        console.warn('[OpenRig2D] Transition sheet skipped:', tname, e);
      }
    }
    return data;
  }

  setParam(pid, val, { manual = false } = {}) {
    const spec = this.paramSpecs.get(pid);
    const clamped = spec ? Math.max(spec.min, Math.min(spec.max, val)) : val;
    this.baseParams[pid] = clamped;
    this.params[pid] = clamped;
    if (manual) this.manualParams.add(pid);
  }

  /**
   * Hybrid State-Machine Transition: if a registered WebP Start-End Transition Clip matches
   * `(pid, curVal -> targetVal)` forward or reverse, plays the smooth GPU sprite-sheet transition
   * and seamlessly hands control back to 60fps real-time rigging!
   */
  transitionParam(pid, targetVal, { manual = true } = {}) {
    const curVal = this.baseParams[pid] ?? this.paramSpecs.get(pid)?.default ?? 0;
    // Skip ArmPose transition if current outfit blocks arm pose
    if (pid === 'ParamArmPose') {
      const outfits = this.model?.metadata?.wardrobe?.outfits || {};
      const curOutfit = String(Math.round(this.baseParams.ParamOutfit ?? 0));
      if (outfits[curOutfit]?.blocks_arm_pose) {
        this.setParam(pid, targetVal, { manual });
        return false;
      }
    }
    let matched = null;
    let reverse = false;
    for (const clip of this.transitionClips.values()) {
      if (clip.param !== pid) continue;
      if (Math.abs(clip.from - curVal) < 0.05 && Math.abs(clip.to - targetVal) < 0.05) {
        matched = clip; reverse = false; break;
      }
      if (Math.abs(clip.to - curVal) < 0.05 && Math.abs(clip.from - targetVal) < 0.05) {
        matched = clip; reverse = true; break;
      }
    }
    if (!matched) {
      this.setParam(pid, targetVal, { manual });
      return false;
    }
    this.activeTransition = {
      clip: matched,
      reverse,
      elapsed: 0,
      duration: Math.max(matched.duration || 0.55, 0.1),
      targetParam: pid,
      targetVal,
      manual,
    };
    return true;
  }

  resetAllParams() {
    this.manualParams.clear();
    this.activeExpressions.clear();
    for (const [pid, spec] of this.paramSpecs) {
      this.baseParams[pid] = spec.default;
      this.params[pid] = spec.default;
    }
  }

  setExpression(name, enabled = true) {
    if (!enabled) {
      this.activeExpressions.delete(name);
    } else {
      this.activeExpressions.set(name, 1.0);
    }
  }

  clearExpressions() {
    this.activeExpressions.clear();
  }

  playMotion(name, loop = true) {
    this.activeMotion = name;
    this.motionTime = 0;
    this.motionLoop = loop;
    // When triggering an explicit showcase/action motion, release manual locks on its curves
    if (name && !name.startsWith('Idle_')) {
      const mot = this.model?.motions?.[name];
      if (mot) {
        for (const c of mot.curves) this.manualParams.delete(c.param);
      }
    }
  }

  step(dt, trackerOverrides = null) {
    if (!this.model) return;
    dt = Math.min(Math.max(dt, 1 / 240), 1 / 20);

    // 0. Advance active Hybrid Transition Clip (A <-> B) if playing
    if (this.activeTransition) {
      const tr = this.activeTransition;
      tr.elapsed += dt;
      if (tr.elapsed >= tr.duration) {
        this.setParam(tr.targetParam, tr.targetVal, { manual: tr.manual });
        this.activeTransition = null;
      }
    }

    // 1. Copy user slider baseParams (keep physics outputs untouched before solver)
    for (const [pid, spec] of this.paramSpecs) {
      if (!pid.startsWith('ParamHair') && !pid.includes('Phys')) {
        this.params[pid] = this.baseParams[pid] ?? spec.default;
      }
    }

    // 2. Apply active Motion curves
    if (this.activeMotion && this.model.motions?.[this.activeMotion]) {
      const mot = this.model.motions[this.activeMotion];
      this.motionTime += dt;
      let t = this.motionTime;
      if (this.motionLoop) {
        t = t % Math.max(mot.duration, 1e-4);
      } else if (t >= mot.duration) {
        t = mot.duration;
        this.activeMotion = this.model.motions?.Idle_BreathBlink ? 'Idle_BreathBlink' : null;
        this.motionTime = 0;
        this.motionLoop = true;
      }
      for (const c of mot.curves) {
        const ts = c.times, vs = c.values;
        let val = vs[vs.length - 1];
        if (t <= ts[0]) {
          val = vs[0];
        } else {
          for (let i = 0; i < ts.length - 1; i++) {
            if (t <= ts[i + 1]) {
              const u = (t - ts[i]) / Math.max(ts[i + 1] - ts[i], 1e-6);
              val = vs[i] + (vs[i + 1] - vs[i]) * u;
              break;
            }
          }
        }
        // Idle motion NEVER fights user sliders: eye-open blinks multiply against the user's slider!
        const isIdle = this.activeMotion.startsWith('Idle_');
        if (c.param === 'ParamEyeLOpen' || c.param === 'ParamEyeROpen') {
          if (this.manualParams.has(c.param)) {
            this._setRuntimeParam(c.param, (this.baseParams[c.param] ?? 1.0) * val);
          } else {
            this._setRuntimeParam(c.param, val);
          }
        } else if (isIdle && this.manualParams.has(c.param)) {
          // Keep user's manual slider value untouched during idle
        } else {
          this._setRuntimeParam(c.param, val);
        }
      }
    }

    // 3. Apply live webcam face tracker overrides (takes priority over idle motion!)
    if (trackerOverrides) {
      for (const [pid, val] of Object.entries(trackerOverrides)) {
        this._setRuntimeParam(pid, val);
      }
    }

    // 4. Blend active Expressions (Add / Overwrite / Multiply)
    for (const [ename, weight] of this.activeExpressions) {
      const entries = this.model.expressions?.[ename];
      if (!entries) continue;
      for (const e of entries) {
        const cur = this.params[e.id] ?? 0;
        let nxt = cur;
        if (e.blend === 'Overwrite') nxt = cur * (1 - weight) + e.value * weight;
        else if (e.blend === 'Multiply') nxt = cur * (1 + (e.value - 1) * weight);
        else nxt = cur + e.value * weight;
        this._setRuntimeParam(e.id, nxt);
      }
    }

    // 5. Step critically-damped anti-jitter pendulum physics
    for (const ch of this.model.physics || []) {
      let drive = 0;
      for (const inp of ch.inputs) {
        const spec = this.paramSpecs.get(inp.param);
        if (!spec) continue;
        const span = Math.max(0.5 * (spec.max - spec.min), 1e-4);
        const mid = 0.5 * (spec.max + spec.min);
        let norm = ((this.params[inp.param] ?? mid) - mid) / span;
        if (inp.reflect) norm = -norm;
        drive += norm * (inp.weight / 100.0);
      }
      const st = this.physState.get(ch.id);
      let [pos, vel, prevDrive] = st;
      const vcfg = ch.vertices[ch.vertices.length - 1];
      const accel = vcfg.acceleration ?? 1.35;
      const delay = vcfg.delay ?? 0.85;
      const length = Math.max(vcfg.length ?? 16.0, 4.0);

      const dVel = (drive - prevDrive) / dt;
      const target = Math.max(-1.35, Math.min(1.35, -0.18 * dVel + 0.35 * drive));
      const stiffness = (26.0 * accel) * (16.0 / length);
      const damping = 2.0 * Math.sqrt(stiffness) * (0.42 + 0.32 * delay);
      const acc = stiffness * (target - pos) - damping * vel;
      vel += acc * dt;
      pos = Math.max(-1.25, Math.min(1.25, pos + vel * dt));
      st[0] = pos; st[1] = vel; st[2] = drive;

      for (const out of ch.outputs) {
        let val = pos * (out.scale ?? 1.0) * ((out.weight ?? 100.0) / 100.0);
        if (out.reflect) val = -val;
        this._setRuntimeParam(out.param, val);
      }
    }
  }

  _setRuntimeParam(pid, val) {
    const spec = this.paramSpecs.get(pid);
    this.params[pid] = spec ? Math.max(spec.min, Math.min(spec.max, val)) : val;
  }

  _evalDeformers() {
    const state = new Map();
    for (const [did, d] of this.deformers) {
      if (d.type === 'skin') {
        const mats = [];
        for (const bone of d.bones) {
          let ox = bone.origin[0], oy = bone.origin[1], ang = 0, sc = 1;
          if (bone.axes && bone.axes.length > 0 && bone.keyforms && bone.keyforms.length > 0) {
            const bws = keyformWeights(bone.axes, this.params);
            ox = 0; oy = 0; ang = 0; sc = 0;
            for (const [idx, w] of bws) {
              const kf = bone.keyforms[idx];
              ox += kf.origin[0] * w;
              oy += kf.origin[1] * w;
              ang += kf.angle * w;
              sc += kf.scale * w;
            }
          }
          const rad = (ang * Math.PI) / 180.0;
          const cs = Math.cos(rad) * sc, sn = Math.sin(rad) * sc;
          const rx = bone.origin[0], ry = bone.origin[1];
          const la = cs, lb = -sn, ltx = ox - (la * rx + lb * ry);
          const lc = sn, ld = cs, lty = oy - (lc * rx + ld * ry);
          if (bone.parent >= 0) {
            const [pa, pb, ptx, pc, pd, pty] = mats[bone.parent];
            mats.push([
              pa * la + pb * lc,
              pa * lb + pb * ld,
              pa * ltx + pb * lty + ptx,
              pc * la + pd * lc,
              pc * lb + pd * ld,
              pc * ltx + pd * lty + pty,
            ]);
          } else {
            mats.push([la, lb, ltx, lc, ld, lty]);
          }
        }
        state.set(did, { type: 'skin', mats });
        continue;
      }

      const ws = keyformWeights(d.axes, this.params);
      if (d.type === 'rotation') {
        let ox = 0, oy = 0, ang = 0, sc = 0;
        for (const [idx, w] of ws) {
          const kf = d.keyforms[idx];
          ox += kf.origin[0] * w;
          oy += kf.origin[1] * w;
          ang += kf.angle * w;
          sc += kf.scale * w;
        }
        const rad = (ang * Math.PI) / 180.0;
        state.set(did, {
          type: 'rotation',
          rx: d.origin[0], ry: d.origin[1],
          cx: ox, cy: oy,
          cs: Math.cos(rad) * sc, sn: Math.sin(rad) * sc,
        });
      } else {
        const buf = d._gridBuf;
        buf.fill(0);
        for (const [idx, w] of ws) {
          const src = d._kfs[idx];
          for (let i = 0; i < buf.length; i++) buf[i] += src[i] * w;
        }
        state.set(did, {
          type: 'warp',
          box: d.box_canvas,
          cols: d.cols,
          rows: d.rows,
          grid: buf,
        });
      }
    }
    return state;
  }

  render() {
    if (!this.model || !this.atlasTex) return;
    const gl = this.gl;
    const dpr = window.devicePixelRatio || 1;
    const w = this.fixedSize ? this.fixedSize[0] : Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
    const h = this.fixedSize ? this.fixedSize[1] : Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this._ensureMaskFbo(w, h);

    const cw = this.model.canvas.width;
    const ch = this.model.canvas.height;
    let view;
    if (this.cropRect) {
      const [rx, ry, rw, rh] = this.cropRect;
      view = [rx + rw * 0.5, ry + rh * 0.5, rw * 0.5, rh * 0.5];
    } else {
      const aspectOut = w / h;
      const aspectCan = cw / ch;
      let halfW, halfH;
      if (aspectOut >= aspectCan) {
        halfH = (ch * 0.52) / this.camera.zoom;
        halfW = halfH * aspectOut;
      } else {
        halfW = (cw * 0.52) / this.camera.zoom;
        halfH = halfW / aspectOut;
      }
      view = [cw * 0.5 - this.camera.panX, ch * 0.5 - this.camera.panY, halfW, halfH];
    }

    const defState = this._evalDeformers();
    const evaluated = [];
    const evalById = new Map();

    for (const m of this.meshes) {
      let op = m.opacity_default ?? 1.0;
      const pos = m._workPos;
      if (m._kfOp.length > 0) {
        const ws = keyformWeights(m.axes, this.params);
        op = 0;
        let hasPos = false;
        for (const [idx] of ws) if (m._kfPos[idx]) { hasPos = true; break; }
        if (hasPos) {
          pos.fill(0);
          for (const [idx, wt] of ws) {
            op += m._kfOp[idx] * wt;
            const src = m._kfPos[idx] || m._posRest;
            for (let i = 0; i < pos.length; i++) pos[i] += src[i] * wt;
          }
        } else {
          for (const [idx, wt] of ws) op += m._kfOp[idx] * wt;
          pos.set(m._posRest);
        }
      } else {
        pos.set(m._posRest);
      }

      if (op <= 0.002 && !this._maskIds.has(m.id)) continue;

      let parentId = m.parent;
      const nVerts = pos.length / 2;
      while (parentId) {
        const st = defState.get(parentId);
        if (!st) break;
        if (st.type === 'skin') {
          const sIdx = m._skinIdx, sW = m._skinW, mats = st.mats;
          if (sIdx && sW) {
            for (let i = 0; i < nVerts; i++) {
              const x = pos[2 * i], y = pos[2 * i + 1];
              const b0 = sIdx[2 * i], b1 = sIdx[2 * i + 1];
              const w0 = sW[2 * i], w1 = sW[2 * i + 1];
              const m0 = mats[b0];
              let nx = w0 * (m0[0] * x + m0[1] * y + m0[2]);
              let ny = w0 * (m0[3] * x + m0[4] * y + m0[5]);
              if (w1 > 1e-6) {
                const m1 = mats[b1];
                nx += w1 * (m1[0] * x + m1[1] * y + m1[2]);
                ny += w1 * (m1[3] * x + m1[4] * y + m1[5]);
              }
              pos[2 * i] = nx;
              pos[2 * i + 1] = ny;
            }
          }
        } else if (st.type === 'warp') {
          const [x0, y0, bw, bh] = st.box;
          const cols = st.cols, rows = st.rows, stride = cols + 1, g = st.grid;
          const invBw = cols / Math.max(bw, 1e-6);
          const invBh = rows / Math.max(bh, 1e-6);
          for (let i = 0; i < nVerts; i++) {
            const u = (pos[2 * i] - x0) * invBw;
            const v = (pos[2 * i + 1] - y0) * invBh;
            const ci = Math.max(0, Math.min(cols - 1, Math.floor(u)));
            const ri = Math.max(0, Math.min(rows - 1, Math.floor(v)));
            const fu = u - ci, fv = v - ri;
            const i00 = (ri * stride + ci) * 2;
            const i10 = i00 + 2;
            const i01 = i00 + stride * 2;
            const i11 = i01 + 2;
            const tx = g[i00] + fu * (g[i10] - g[i00]);
            const ty = g[i00 + 1] + fu * (g[i10 + 1] - g[i00 + 1]);
            const bx = g[i01] + fu * (g[i11] - g[i01]);
            const by = g[i01 + 1] + fu * (g[i11 + 1] - g[i01 + 1]);
            pos[2 * i] = tx + fv * (bx - tx);
            pos[2 * i + 1] = ty + fv * (by - ty);
          }
        } else {
          const { rx, ry, cx, cy, cs, sn } = st;
          for (let i = 0; i < nVerts; i++) {
            const dx = pos[2 * i] - rx;
            const dy = pos[2 * i + 1] - ry;
            pos[2 * i] = cx + dx * cs - dy * sn;
            pos[2 * i + 1] = cy + dx * sn + dy * cs;
          }
        }
        parentId = this.deformers.get(parentId)?.parent ?? null;
      }

      const item = { mesh: m, opacity: Math.max(0, Math.min(1, op)) };
      evaluated.push(item);
      evalById.set(m.id, item);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    if (this.transparent) {
      gl.clearColor(0, 0, 0, 0);
    } else {
      gl.clearColor(0.086, 0.11, 0.165, 1.0);
    }
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);

    // Hybrid Transition Clip mode: render exact WebP Sprite Sheet frame inside the same WebGL2 viewport & OBS alpha!
    if (this.activeTransition) {
      const tr = this.activeTransition;
      const c = tr.clip;
      const u = Math.max(0, Math.min(1, tr.elapsed / tr.duration));
      const fFloat = tr.reverse ? (1 - u) * (c.frames - 1) : u * (c.frames - 1);
      const fi = Math.max(0, Math.min(c.frames - 1, Math.round(fFloat)));
      const col = fi % c.cols;
      const row = Math.floor(fi / c.cols);
      const du = 1.0 / c.cols, dv = 1.0 / c.rows;
      const u0 = col * du, v0 = row * dv, u1 = u0 + du, v1 = v0 + dv;
      const [rx, ry, rw, rh] = c.canvas_rect || [0, 0, cw, ch];

      const q = this._quadInterleaved;
      q[0] = rx;      q[1] = ry;      q[2] = u0; q[3] = v0;
      q[4] = rx + rw; q[5] = ry;      q[6] = u1; q[7] = v0;
      q[8] = rx + rw; q[9] = ry + rh; q[10] = u1; q[11] = v1;
      q[12] = rx;     q[13] = ry + rh; q[14] = u0; q[15] = v1;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, c.tex);
      gl.bindVertexArray(this.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, q, gl.STREAM_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this._quadIndices, gl.STREAM_DRAW);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.progBase);
      gl.uniform4fv(gl.getUniformLocation(this.progBase, 'u_view'), view);
      gl.uniform1i(gl.getUniformLocation(this.progBase, 'u_tex'), 0);
      gl.uniform1f(gl.getUniformLocation(this.progBase, 'u_opacity'), 1.0);
      gl.uniform1i(gl.getUniformLocation(this.progBase, 'u_mode'), 0);
      gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);
      return;
    }

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
    gl.bindVertexArray(this.vao);

    const drawMesh = (m, prog, opacity, mode, useMask) => {
      const nVerts = m._posRest.length / 2;
      const inter = m._interleaved;
      const pos = m._workPos;
      const uvs = m._uvs;
      for (let i = 0; i < nVerts; i++) {
        inter[4 * i] = pos[2 * i];
        inter[4 * i + 1] = pos[2 * i + 1];
        inter[4 * i + 2] = uvs[2 * i];
        inter[4 * i + 3] = uvs[2 * i + 1];
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, inter, gl.STREAM_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m._indices, gl.STREAM_DRAW);

      gl.useProgram(prog);
      gl.uniform4fv(gl.getUniformLocation(prog, 'u_view'), view);
      gl.uniform1i(gl.getUniformLocation(prog, 'u_tex'), 0);
      gl.uniform1f(gl.getUniformLocation(prog, 'u_opacity'), opacity);
      gl.uniform1i(gl.getUniformLocation(prog, 'u_mode'), mode);
      if (useMask) {
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
        gl.uniform1i(gl.getUniformLocation(prog, 'u_mask'), 1);
        gl.uniform2f(gl.getUniformLocation(prog, 'u_res'), w, h);
      }
      gl.drawElements(gl.TRIANGLES, m._indices.length, gl.UNSIGNED_INT, 0);
    };

    let activeMaskId = null;
    for (const item of evaluated) {
      if (item.opacity <= 0.002) continue;
      const m = item.mesh;
      const maskItem = m.clip_mask ? evalById.get(m.clip_mask) : null;
      const useMask = !!(maskItem && maskItem.opacity > 0.002);

      if (useMask && activeMaskId !== m.clip_mask) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.maskFbo);
        gl.viewport(0, 0, w, h);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.blendFunc(gl.ONE, gl.ZERO);
        drawMesh(maskItem.mesh, this.progBase, maskItem.opacity, 0, false);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, w, h);
        activeMaskId = m.clip_mask;
      }

      let mode = 0;
      if (m.blend === 'multiply') {
        gl.blendFunc(gl.DST_COLOR, gl.ZERO);
        mode = 1;
      } else if (m.blend === 'add') {
        gl.blendFunc(gl.ONE, gl.ONE);
        mode = 2;
      } else {
        gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        mode = 0;
      }

      drawMesh(m, useMask ? this.progMasked : this.progBase, item.opacity, mode, useMask);
    }
    gl.bindVertexArray(null);
  }
}
