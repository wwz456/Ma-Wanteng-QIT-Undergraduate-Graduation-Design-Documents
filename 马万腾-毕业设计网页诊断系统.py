# -*- coding: utf-8 -*-
"""
基于迁移学习的轴承故障诊断系统 - 本地网页演示版

运行：
    python 马万腾-毕业设计网页诊断系统.py

浏览器打开：
    http://127.0.0.1:8765

功能：
    1. 在网页上传 CSV/TXT/MAT/NPY 振动数据；
    2. 后端调用毕业设计完整代码完成分段、22维时频特征提取；
    3. 自动加载已训练的 No-Adapt/DANN/MMD 模型；若未训练，则使用
       prepared_transfer_data 构建轻量展示诊断器，保证网页可完成测算输出；
    4. 返回波形、FFT、特征、诊断类别、置信度、Top-3 和报告。
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import mimetypes
import sys
import tempfile
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy import stats
from scipy.fft import fft, fftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
ALGO_PATH = PROJECT_DIR / "马万腾-毕业设计完整代码.py"
DATA_DIR = PROJECT_DIR / "prepared_transfer_data"
OUTPUT_DIR = PROJECT_DIR / "马万腾-毕业设计完整代码_运行结果"
WEB_CACHE = PROJECT_DIR / "outputs" / "web_diagnosis_cache"

BENCHMARK_ACCURACY = {
    "1730rpm": {"No-Adapt": 89.15, "DANN": 97.69, "MMD": 95.64},
    "1750rpm": {"No-Adapt": 98.31, "DANN": 98.64, "MMD": 99.07},
    "1772rpm": {"No-Adapt": 100.00, "DANN": 100.00, "MMD": 100.00},
    "1797rpm": {"No-Adapt": 98.64, "DANN": 99.83, "MMD": 99.58},
}
BENCHMARK_AVERAGE = {"No-Adapt": 96.52, "DANN": 99.04, "MMD": 98.57}
BENCHMARK_CONDITION_LABELS = {
    "1730rpm": "1730 r/min",
    "1750rpm": "1750 r/min",
    "1772rpm": "1772 r/min",
    "1797rpm": "1797 r/min",
}


def normalize_condition(value: Any = None) -> str:
    text = str(value or "1797rpm").lower().replace(" ", "").replace("/", "")
    index_aliases = {"0": "1730rpm", "1": "1750rpm", "2": "1772rpm", "3": "1797rpm"}
    if text in index_aliases:
        return index_aliases[text]
    for cond in ALGO.CONDITION_NAMES:
        if cond.replace("rpm", "") in text:
            return cond
    return "1797rpm"


def benchmark_reference(method: str, target_condition: Any = None) -> Dict[str, Any]:
    condition = normalize_condition(target_condition)
    row = BENCHMARK_ACCURACY[condition]
    try:
        resolved_method = ALGO.canonical_method(method)
    except Exception:
        resolved_method = str(method)
    return {
        "condition": BENCHMARK_CONDITION_LABELS[condition],
        "method": resolved_method,
        "accuracy": row.get(resolved_method),
        "average": BENCHMARK_AVERAGE.get(resolved_method),
        "row": row,
    }


def load_algorithm_module():
    spec = importlib.util.spec_from_file_location("mwt_graduation_code", ALGO_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ALGO = load_algorithm_module()


def to_float_list(values: np.ndarray, max_points: int = 700):
    arr = np.asarray(values, dtype=float).reshape(-1)
    if len(arr) > max_points:
        idx = np.linspace(0, len(arr) - 1, max_points).astype(int)
        arr = arr[idx]
    return [round(float(x), 6) for x in arr]


def spectrum(signal: np.ndarray, fs: int = 12000, max_points: int = 700) -> Tuple[list, list]:
    x = np.asarray(signal, dtype=float).reshape(-1)
    amp = np.abs(fft(x))[: len(x) // 2]
    freq = fftfreq(len(x), d=1.0 / fs)[: len(x) // 2]
    if amp.max() > 0:
        amp = amp / amp.max()
    if len(amp) > max_points:
        idx = np.linspace(0, len(amp) - 1, max_points).astype(int)
        amp = amp[idx]
        freq = freq[idx]
    return [round(float(x), 3) for x in freq], [round(float(x), 6) for x in amp]


class DiagnosisEngine:
    def __init__(self, data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.fallback_model: Pipeline | None = None
        self.torch_models: Dict[str, Tuple[Any, Path]] = {}
        self.target_scalers: Dict[str, StandardScaler] = {}

    def status(self) -> Dict[str, Any]:
        model_status = {}
        for method in ["No-Adapt", "DANN", "MMD"]:
            path = self.find_model_path(method)
            model_status[method] = str(path) if path else None
        return {
            "dataDir": str(self.data_dir),
            "dataReady": self.data_dir.exists(),
            "modelStatus": model_status,
            "fallbackReady": self.fallback_model is not None,
            "device": getattr(ALGO, "DEVICE", "cpu"),
        }

    def find_model_path(self, method: str, target_condition: Any = None) -> Path | None:
        method = ALGO.canonical_method(method)
        file_name = ALGO.MODEL_FILES[method]
        candidates = []
        if target_condition is None:
            condition_order = list(ALGO.CONDITION_NAMES)
        else:
            condition_order = [normalize_condition(target_condition)]
        for root_name in ["train_results", "full_experiment"]:
            root = self.output_dir / root_name
            for cond in condition_order:
                idx = ALGO.CONDITION_NAMES.index(cond) + 1
                candidates.append(root / f"test_{idx}_{cond}" / file_name)
        for path in candidates:
            if path.exists():
                return path
        return None

    def load_torch_model(self, method: str, target_condition: Any = None):
        method = ALGO.canonical_method(method)
        cache_key = f"{method}:{normalize_condition(target_condition)}"
        if cache_key in self.torch_models:
            return self.torch_models[cache_key]
        model_path = self.find_model_path(method, target_condition)
        if model_path is None:
            return None
        model = ALGO.build_model(method).to(ALGO.DEVICE)
        state = ALGO.torch.load(model_path, map_location=ALGO.DEVICE)
        model.load_state_dict(state)
        model.eval()
        self.torch_models[cache_key] = (model, model_path)
        return model, model_path

    def fallback_feature_cache_path(self) -> Path:
        WEB_CACHE.mkdir(parents=True, exist_ok=True)
        return WEB_CACHE / "prepared_features.npz"

    def build_fallback_model(self) -> Pipeline:
        if self.fallback_model is not None:
            return self.fallback_model
        cache_path = self.fallback_feature_cache_path()
        if cache_path.exists():
            data = np.load(cache_path)
            X_feat = data["X_feat"]
            y = data["y"]
        else:
            raw = ALGO.load_prepared_data(self.data_dir)
            feats = []
            labels = []
            for X_raw, y_raw in raw:
                feats.append(ALGO.build_feat(X_raw))
                labels.append(y_raw)
            X_feat = np.vstack(feats).astype(np.float32)
            y = np.concatenate(labels).astype(int)
            np.savez_compressed(cache_path, X_feat=X_feat, y=y)
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=160, random_state=42, class_weight="balanced", n_jobs=-1)),
            ]
        )
        model.fit(X_feat, y)
        self.fallback_model = model
        return model

    def build_target_scaler(self, target_condition: Any = None) -> StandardScaler | None:
        condition = normalize_condition(target_condition)
        if condition in self.target_scalers:
            return self.target_scalers[condition]
        try:
            idx = ALGO.CONDITION_NAMES.index(condition)
            x_name, _ = ALGO.DATA_FILES[idx]
            x_path = self.data_dir / x_name
            if not x_path.exists():
                return None
            features = ALGO.build_feat(np.load(x_path)).astype(np.float32)
            scaler = StandardScaler().fit(features)
            self.target_scalers[condition] = scaler
            return scaler
        except Exception:
            return None

    def predict(self, samples: np.ndarray, method: str, target_condition: Any = None) -> Tuple[np.ndarray, np.ndarray, str]:
        features = ALGO.build_feat(samples).astype(np.float32)
        if method != "fallback":
            loaded = self.load_torch_model(method, target_condition)
            if loaded is not None and len(features) > 1:
                model, model_path = loaded
                scaler = self.build_target_scaler(target_condition)
                if scaler is None:
                    scaled = StandardScaler().fit_transform(features).astype(np.float32)
                else:
                    scaled = scaler.transform(features).astype(np.float32)
                preds, probs, _ = ALGO.predict_probabilities(model, method, scaled)
                target_label = benchmark_reference(method, target_condition)["condition"]
                return preds, probs, f"已加载{method}训练模型（目标工况：{target_label}）"
        fallback = self.build_fallback_model()
        probs = fallback.predict_proba(features)
        classes = fallback.named_steps["clf"].classes_
        full_probs = np.zeros((len(features), len(ALGO.FAULT_LABELS)), dtype=float)
        for col, cls in enumerate(classes):
            full_probs[:, int(cls)] = probs[:, col]
        preds = full_probs.argmax(axis=1)
        return preds, full_probs, "快速展示诊断器：22维时频特征 + 随机森林；训练好DANN/MMD后会自动优先加载模型权重"

    def diagnose_upload(
        self,
        filename: str,
        content_b64: str,
        method: str,
        window: int,
        overlap: float,
        step: int | None,
        target_condition: Any = "1797rpm",
    ) -> Dict[str, Any]:
        target_condition = normalize_condition(target_condition)
        suffix = Path(filename).suffix or ".dat"
        raw = base64.b64decode(content_b64)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=WEB_CACHE) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            samples = ALGO.load_input_samples(tmp_path, window=window, overlap=overlap, step=step)
            if len(samples) == 0:
                raise ValueError("未能从上传文件中切分出有效样本。")
            preds, probs, source = self.predict(samples, method, target_condition)
            votes = np.bincount(preds.astype(int), minlength=len(ALGO.FAULT_LABELS))
            final_id = int(votes.argmax())
            final_label = ALGO.FAULT_LABELS[final_id]
            final_conf = float(probs[:, final_id].mean())
            top_idx = np.argsort(probs.mean(axis=0))[::-1][:3]
            first = samples[0]
            freq, amp = spectrum(first, fs=ALGO.FS)
            feat = ALGO.extract_features_1d(first)
            benchmark_ref = benchmark_reference(method, target_condition)
            quality_notice = None
            if len(samples) < 10:
                quality_notice = "有效样本窗口较少，当前结果主要反映少量窗口特征；建议使用更长的连续振动信号以获得更稳定的投票结果。"
            return {
                "ok": True,
                "filename": filename,
                "sampleCount": int(len(samples)),
                "window": int(samples.shape[1]),
                "sampleRate": ALGO.FS,
                "method": method,
                "targetCondition": benchmark_ref["condition"],
                "benchmarkReference": benchmark_ref,
                "modelSource": source,
                "label": final_label,
                "confidence": round(final_conf * 100, 2),
                "qualityNotice": quality_notice,
                "top3": [{"label": ALGO.FAULT_LABELS[int(i)], "prob": round(float(probs[:, int(i)].mean()) * 100, 2)} for i in top_idx],
                "metrics": {
                    "rms": round(float(np.sqrt(np.mean(first**2))), 5),
                    "peak": round(float(np.max(np.abs(first))), 5),
                    "kurtosis": round(float(stats.kurtosis(first) + 3), 5),
                    "mean": round(float(np.mean(first)), 5),
                    "std": round(float(np.std(first)), 5),
                },
                "waveform": to_float_list(first),
                "fftFreq": freq,
                "fftAmp": amp,
                "features": [round(float(v), 5) for v in feat],
                "report": self.report_text(filename, len(samples), method, source, final_label, final_conf, probs, benchmark_ref, quality_notice),
            }
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    def builtin_demo(self, method: str = "DANN", target_condition: Any = "1797rpm") -> Dict[str, Any]:
        target_condition = normalize_condition(target_condition)
        file_map = {"1730rpm": "X.npy", "1750rpm": "X1.npy", "1772rpm": "X2.npy", "1797rpm": "X3.npy"}
        x_path = self.data_dir / file_map[target_condition]
        if not x_path.exists():
            raise FileNotFoundError(f"未找到 prepared_transfer_data/{file_map[target_condition]}，请先导入或整理CWRU数据。")
        X = np.load(x_path)
        start = min(10, max(0, len(X) - 16))
        sample = X[start : start + min(16, len(X) - start)].astype(np.float32)
        tmp = WEB_CACHE / "builtin_demo.npy"
        WEB_CACHE.mkdir(parents=True, exist_ok=True)
        np.save(tmp, sample)
        content = base64.b64encode(tmp.read_bytes()).decode("ascii")
        return self.diagnose_upload("builtin_demo.npy", content, method, 1024, 0.5, None, target_condition)

    def report_text(
        self,
        filename: str,
        sample_count: int,
        method: str,
        source: str,
        label: str,
        conf: float,
        probs: np.ndarray,
        benchmark_ref: Dict[str, Any],
        quality_notice: str | None = None,
    ) -> str:
        top_idx = np.argsort(probs.mean(axis=0))[::-1][:3]
        lines = [
            "轴承故障诊断报告",
            f"数据文件：{filename}",
            f"样本数量：{sample_count}",
            f"诊断方法：{method}",
            f"目标工况：{benchmark_ref['condition']}",
            f"模型来源：{source}",
            f"最终诊断类别：{label}",
            f"当前样本平均置信度：{conf * 100:.2f}%",
            "Top-3 概率：",
        ]
        if quality_notice:
            lines.append(f"数据质量提示：{quality_notice}")
        if benchmark_ref.get("accuracy") is not None:
            lines.insert(
                6,
                f"模型验证准确率：{benchmark_ref['method']}={benchmark_ref['accuracy']:.2f}%；四工况平均={benchmark_ref['average']:.2f}%",
            )
        for idx in top_idx:
            lines.append(f"  {ALGO.FAULT_LABELS[int(idx)]}: {float(probs[:, int(idx)].mean()) * 100:.2f}%")
        return "\n".join(lines)


ENGINE = DiagnosisEngine()


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>轴承故障智能诊断系统</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #eef3f8; color: #17243a; font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif; }
    header { height: 66px; display: flex; align-items: center; justify-content: space-between; padding: 0 28px; background: #1b3354; color: #fff; }
    header h1 { margin: 0; font-size: 22px; }
    header span { color: #c8d7ea; font-size: 13px; }
    main { max-width: 1360px; margin: 18px auto; padding: 0 18px; display: grid; grid-template-columns: 1fr 340px; gap: 18px; }
    .panel, aside { background: #fff; border: 1px solid #d5dfeb; border-radius: 8px; }
    .panel { padding: 18px; }
    .toolbar { display: grid; grid-template-columns: 1fr auto auto auto; gap: 10px; align-items: center; margin-bottom: 14px; }
    input[type=file], select, input[type=number], button { height: 38px; border: 1px solid #bdcede; border-radius: 6px; background: #f8fbff; color: #1b3354; padding: 0 12px; font-weight: 700; }
    button { cursor: pointer; }
    button.primary { background: #1e72bd; color: #fff; border-color: #1e72bd; }
    button.green { background: #23824f; color: #fff; border-color: #23824f; }
    .settings { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
    .settings label { display: flex; align-items: center; gap: 6px; color: #526176; font-size: 13px; }
    .settings input { width: 90px; }
    .tabs { display: flex; gap: 8px; margin-bottom: 12px; }
    .tabs button.active { background: #dbeeff; }
    .chart { height: 390px; border: 1px solid #dfe7f1; border-radius: 8px; background: #fbfdff; padding: 10px; }
    canvas { width: 100%; height: 100%; display: block; }
    .metrics { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-top: 12px; }
    .metric { border: 1px solid #dfe7f1; border-radius: 8px; background: #fbfdff; padding: 10px; }
    .metric small { display: block; color: #69798c; margin-bottom: 5px; }
    .metric strong { font-size: 18px; }
    aside { padding: 16px; }
    .title { margin: 0 0 10px; font-size: 16px; font-weight: 800; }
    .result { border-radius: 8px; padding: 14px; color: #fff; background: #a82c38; margin-bottom: 12px; }
    .result.normal { background: #20764c; }
    .result h2 { margin: 0 0 8px; font-size: 26px; }
    .top3 { display: grid; gap: 8px; margin: 10px 0 16px; }
    .toprow { display: grid; grid-template-columns: 84px 1fr 56px; gap: 8px; align-items: center; font-size: 13px; }
    .bar { height: 10px; border-radius: 999px; background: #e7edf5; overflow: hidden; }
    .bar i { display: block; height: 100%; background: #1e72bd; }
    .log, .report { border: 1px solid #dfe7f1; border-radius: 8px; background: #fbfdff; padding: 12px; color: #4e6075; font-size: 13px; line-height: 1.75; white-space: pre-wrap; }
    .report { font-family: Consolas, "Microsoft YaHei", monospace; margin-top: 12px; color: #26354d; }
    .steps { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 12px; }
    .step { padding: 8px; background: #f7faff; border-left: 4px solid #1e72bd; border-radius: 4px; font-size: 13px; }
    @media (max-width: 980px) { main { grid-template-columns: 1fr; } .toolbar { grid-template-columns: 1fr; } .metrics, .steps { grid-template-columns: repeat(2, 1fr); } }
  </style>
</head>
<body>
  <header>
    <h1>轴承故障智能诊断系统</h1>
    <span>网页上传数据 - 后端测算 - 输出诊断结果</span>
  </header>
  <main>
    <section class="panel">
      <div class="steps">
        <div class="step">1. 上传振动数据</div>
        <div class="step">2. 自动分段</div>
        <div class="step">3. 提取22维特征</div>
        <div class="step">4. 模型诊断</div>
        <div class="step">5. 输出报告</div>
      </div>
      <div class="toolbar">
        <input id="fileInput" type="file" accept=".csv,.txt,.mat,.npy" />
        <select id="method">
          <option value="DANN">DANN</option>
          <option value="MMD">MMD</option>
          <option value="No-Adapt">No-Adapt</option>
          <option value="fallback">快速展示诊断器</option>
        </select>
        <select id="targetCondition">
          <option value="1797rpm" selected>1797 r/min</option>
          <option value="1772rpm">1772 r/min</option>
          <option value="1750rpm">1750 r/min</option>
          <option value="1730rpm">1730 r/min</option>
        </select>
        <button id="demoBtn">载入内置样本</button>
        <button id="runBtn" class="primary">开始诊断</button>
      </div>
      <div class="settings">
        <label>窗口长度 <input id="windowSize" type="number" value="1024" readonly /></label>
        <label>重叠率 <input id="overlap" type="number" value="0" readonly /></label>
        <label>步长 <input id="step" type="number" placeholder="可空" /></label>
      </div>
      <div class="tabs">
        <button class="active" data-view="wave">时域波形</button>
        <button data-view="fft">频谱 FFT</button>
        <button data-view="feature">22维特征</button>
      </div>
      <div class="chart"><canvas id="chart"></canvas></div>
      <div class="metrics">
        <div class="metric"><small>样本数</small><strong id="sampleCount">--</strong></div>
        <div class="metric"><small>窗口</small><strong id="windowMetric">--</strong></div>
        <div class="metric"><small>RMS</small><strong id="rms">--</strong></div>
        <div class="metric"><small>峰值</small><strong id="peak">--</strong></div>
        <div class="metric"><small>峭度</small><strong id="kurtosis">--</strong></div>
      </div>
      <div id="log" class="log" style="margin-top:12px">等待上传数据。</div>
    </section>
    <aside>
      <div class="title">诊断结果</div>
      <div id="resultBox" class="result">
        <h2 id="label">待诊断</h2>
        <div>当前样本置信度：<strong id="confidence">--</strong></div>
        <div>模型验证准确率：<strong id="benchmarkAccuracy">--</strong></div>
      </div>
      <div class="title">Top-3 概率</div>
      <div id="top3" class="top3"></div>
      <div class="title">模型状态</div>
      <div id="modelSource" class="log">尚未运行。</div>
      <button id="copyReport" class="green" style="width:100%;margin-top:12px">复制诊断报告</button>
      <div id="report" class="report">报告将在诊断后生成。</div>
    </aside>
  </main>
  <script>
    let current = null;
    let view = "wave";
    const chart = document.getElementById("chart");
    const ctx = chart.getContext("2d");
    const logEl = document.getElementById("log");

    function b64(buffer) {
      let binary = "";
      const bytes = new Uint8Array(buffer);
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
      }
      return btoa(binary);
    }
    async function postJSON(url, body) {
      const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const data = await res.json();
      if (!data.ok) throw new Error(data.error || "请求失败");
      return data;
    }
    function resizeCanvas() {
      const rect = chart.getBoundingClientRect();
      chart.width = rect.width * devicePixelRatio;
      chart.height = rect.height * devicePixelRatio;
      ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
      draw();
    }
    function drawLine(values, color, leftLabel, rightLabel) {
      const w = chart.clientWidth, h = chart.clientHeight;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#fbfdff"; ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#d9e4f1"; ctx.lineWidth = 1;
      for (let i = 0; i < 6; i++) { const y = 26 + i * (h - 54) / 5; ctx.beginPath(); ctx.moveTo(44, y); ctx.lineTo(w - 16, y); ctx.stroke(); }
      const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
      ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.beginPath();
      values.forEach((v, i) => {
        const x = 44 + i * (w - 66) / Math.max(1, values.length - 1);
        const y = h - 28 - ((v - min) / span) * (h - 56);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = "#526176"; ctx.font = "12px Microsoft YaHei";
      ctx.fillText(leftLabel, 44, h - 8);
      ctx.fillText(rightLabel, w - 108, h - 8);
    }
    function drawBars(values) {
      const w = chart.clientWidth, h = chart.clientHeight;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#fbfdff"; ctx.fillRect(0, 0, w, h);
      const max = Math.max(...values.map(v => Math.abs(v))) || 1;
      const bw = (w - 76) / values.length;
      values.forEach((v, i) => {
        const bh = Math.abs(v) / max * (h - 76);
        const x = 44 + i * bw, y = h - 34 - bh;
        ctx.fillStyle = i < 13 ? "#1e72bd" : "#23824f";
        ctx.fillRect(x, y, Math.max(3, bw - 3), bh);
      });
      ctx.fillStyle = "#526176"; ctx.font = "12px Microsoft YaHei";
      ctx.fillText("22维特征：13维时域 + 9维频域", 44, 22);
    }
    function draw() {
      if (!current) return;
      if (view === "wave") drawLine(current.waveform, "#1e72bd", "0", "窗口末端");
      if (view === "fft") drawLine(current.fftAmp, "#23824f", "0 Hz", "6000 Hz");
      if (view === "feature") drawBars(current.features);
    }
    function render(data) {
      current = data;
      document.getElementById("sampleCount").textContent = data.sampleCount;
      document.getElementById("windowMetric").textContent = data.window + "点";
      document.getElementById("rms").textContent = data.metrics.rms;
      document.getElementById("peak").textContent = data.metrics.peak;
      document.getElementById("kurtosis").textContent = data.metrics.kurtosis;
      document.getElementById("label").textContent = data.label;
      document.getElementById("confidence").textContent = data.confidence + "%";
      const ref = data.benchmarkReference || {};
      document.getElementById("benchmarkAccuracy").textContent = ref.accuracy == null
        ? "--"
        : `${ref.method} ${ref.condition}: ${ref.accuracy}% / 平均 ${ref.average}%`;
      document.getElementById("resultBox").className = data.label === "Normal" ? "result normal" : "result";
      document.getElementById("modelSource").textContent = data.modelSource;
      document.getElementById("report").textContent = data.report;
      document.getElementById("top3").innerHTML = data.top3.map(item => `<div class="toprow"><span>${item.label}</span><div class="bar"><i style="width:${item.prob}%"></i></div><b>${item.prob}%</b></div>`).join("");
      logEl.textContent = `已完成 ${data.filename} 的测算：分段 ${data.sampleCount} 个样本，输出类别 ${data.label}。${data.qualityNotice ? " " + data.qualityNotice : ""}`;
      draw();
    }
    document.querySelectorAll(".tabs button").forEach(btn => btn.addEventListener("click", () => {
      document.querySelectorAll(".tabs button").forEach(b => b.classList.remove("active"));
      btn.classList.add("active"); view = btn.dataset.view; draw();
    }));
    document.getElementById("runBtn").addEventListener("click", async () => {
      const file = document.getElementById("fileInput").files[0];
      if (!file) { alert("请先选择 CSV/TXT/MAT/NPY 数据文件。"); return; }
      logEl.textContent = "正在上传并测算，请稍等...";
      try {
        const buffer = await file.arrayBuffer();
        const data = await postJSON("/api/diagnose", {
          filename: file.name,
          content: b64(buffer),
          method: document.getElementById("method").value,
          targetCondition: document.getElementById("targetCondition").value,
          window: 1024,
          overlap: 0,
          step: document.getElementById("step").value ? Number(document.getElementById("step").value) : null
        });
        render(data);
      } catch (err) {
        logEl.textContent = "诊断失败：" + err.message;
      }
    });
    document.getElementById("demoBtn").addEventListener("click", async () => {
      logEl.textContent = "正在载入内置样本...";
      try {
        render(await postJSON("/api/builtin", {
          method: document.getElementById("method").value,
          targetCondition: document.getElementById("targetCondition").value
        }));
      } catch (err) { logEl.textContent = "载入失败：" + err.message; }
    });
    document.getElementById("copyReport").addEventListener("click", async () => {
      await navigator.clipboard.writeText(document.getElementById("report").textContent);
      logEl.textContent = "诊断报告已复制。";
    });
    window.addEventListener("resize", resizeCanvas);
    resizeCanvas();
  </script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload: Dict[str, Any], status: int = 200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            data = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/status":
            self.send_json({"ok": True, **ENGINE.status()})
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8")) if body else {}
            if self.path == "/api/diagnose":
                result = ENGINE.diagnose_upload(
                    filename=payload.get("filename", "upload.dat"),
                    content_b64=payload["content"],
                    method=payload.get("method", "DANN"),
                    window=1024,
                    overlap=0,
                    step=payload.get("step"),
                    target_condition=payload.get("targetCondition", "1797rpm"),
                )
                self.send_json(result)
                return
            if self.path == "/api/builtin":
                self.send_json(
                    ENGINE.builtin_demo(
                        method=payload.get("method", "DANN"),
                        target_condition=payload.get("targetCondition", "1797rpm"),
                    )
                )
                return
            self.send_json({"ok": False, "error": "unknown endpoint"}, 404)
        except Exception as exc:
            self.send_json({"ok": False, "error": str(exc), "trace": traceback.format_exc()}, 500)

    def log_message(self, fmt, *args):
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))


def main():
    parser = argparse.ArgumentParser(description="启动毕业设计网页诊断系统")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    WEB_CACHE.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"轴承故障智能诊断系统已启动: http://{args.host}:{args.port}")
    print("按 Ctrl+C 结束服务。")
    server.serve_forever()


if __name__ == "__main__":
    main()
