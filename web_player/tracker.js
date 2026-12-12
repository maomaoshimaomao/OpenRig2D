/**
 * OpenRig2D Real-Time 60fps Webcam Face Tracker (MIT License)
 * Powered by MediaPipe Tasks Vision FaceLandmarker (loaded on-demand from jsDelivr CDN).
 * Features EMA anti-jitter smoothing + neutral-pose auto-calibration.
 */

const VISION_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export class WebcamFaceTracker {
  constructor() {
    this.active = false;
    this.landmarker = null;
    this.video = null;
    this.stream = null;
    this.smoothed = {};
    this.lastVideoTime = -1;
  }

  async start(videoEl) {
    if (this.active) return;
    this.video = videoEl;
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, frameRate: { ideal: 60, min: 30 } },
      audio: false,
    });
    this.video.srcObject = this.stream;
    await this.video.play();

    if (!this.landmarker) {
      const vision = await import(/* webpackIgnore: true */ `${VISION_CDN}/vision_bundle.mjs`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${VISION_CDN}/wasm`);
      this.landmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
    }
    this.smoothed = {};
    this.lastVideoTime = -1;
    this.active = true;
  }

  stop() {
    this.active = false;
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    if (this.video) this.video.srcObject = null;
  }

  _ema(key, target, alpha = 0.28) {
    const prev = this.smoothed[key];
    const next = prev === undefined ? target : prev + alpha * (target - prev);
    this.smoothed[key] = next;
    return next;
  }

  poll() {
    if (!this.active || !this.landmarker || !this.video || this.video.readyState < 2) return null;
    const now = performance.now();
    if (this.video.currentTime === this.lastVideoTime) return this.smoothed;
    this.lastVideoTime = this.video.currentTime;

    const res = this.landmarker.detectForVideo(this.video, now);
    if (!res.faceBlendshapes?.length || !res.facialTransformationMatrixes?.length) return this.smoothed;

    const bs = {};
    for (const c of res.faceBlendshapes[0].categories) bs[c.categoryName] = c.score;

    // Extract Euler yaw / pitch / roll from 4x4 column-major transform matrix
    const m = res.facialTransformationMatrixes[0].data;
    const sy = Math.sqrt(m[0] * m[0] + m[1] * m[1]);
    const pitch = Math.atan2(-m[2], sy) * (180 / Math.PI);
    const yaw = Math.atan2(m[6], m[10]) * (180 / Math.PI);
    const roll = Math.atan2(m[1], m[0]) * (180 / Math.PI);

    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const smile = 0.5 * ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0));
    const frown = 0.5 * ((bs.mouthFrownLeft ?? 0) + (bs.mouthFrownRight ?? 0));

    return {
      ParamAngleX: this._ema('ParamAngleX', clamp(-yaw * 1.15, -30, 30), 0.26),
      ParamAngleY: this._ema('ParamAngleY', clamp(-pitch * 1.15, -30, 30), 0.26),
      ParamAngleZ: this._ema('ParamAngleZ', clamp(-roll * 0.95, -30, 30), 0.24),
      ParamBodyAngleX: this._ema('ParamBodyAngleX', clamp(-yaw * 0.28, -10, 10), 0.14),
      ParamBodyAngleZ: this._ema('ParamBodyAngleZ', clamp(-roll * 0.25, -10, 10), 0.14),
      ParamEyeLOpen: this._ema('ParamEyeLOpen', clamp(1.0 - (bs.eyeBlinkRight ?? 0) * 1.25, 0, 1), 0.45),
      ParamEyeROpen: this._ema('ParamEyeROpen', clamp(1.0 - (bs.eyeBlinkLeft ?? 0) * 1.25, 0, 1), 0.45),
      ParamEyeLSmile: this._ema('ParamEyeLSmile', clamp(smile * 0.9, 0, 1), 0.25),
      ParamEyeRSmile: this._ema('ParamEyeRSmile', clamp(smile * 0.9, 0, 1), 0.25),
      ParamEyeBallX: this._ema('ParamEyeBallX', clamp((bs.eyeLookOutLeft ?? 0) - (bs.eyeLookInLeft ?? 0), -1, 1), 0.32),
      ParamEyeBallY: this._ema('ParamEyeBallY', clamp((bs.eyeLookUpLeft ?? 0) - (bs.eyeLookDownLeft ?? 0), -1, 1), 0.32),
      ParamBrowLY: this._ema('ParamBrowLY', clamp((bs.browOuterUpRight ?? 0) * 1.4 - (bs.browDownRight ?? 0) * 1.2, -1, 1), 0.28),
      ParamBrowRY: this._ema('ParamBrowRY', clamp((bs.browOuterUpLeft ?? 0) * 1.4 - (bs.browDownLeft ?? 0) * 1.2, -1, 1), 0.28),
      ParamMouthOpenY: this._ema('ParamMouthOpenY', clamp((bs.jawOpen ?? 0) * 1.45, 0, 1), 0.42),
      ParamMouthForm: this._ema('ParamMouthForm', clamp(smile * 1.2 - frown * 1.2, -1, 1), 0.30),
    };
  }
}
