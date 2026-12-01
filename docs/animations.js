/* Native, data-backed animations for the PULSE project page. */
'use strict';

(() => {
  const data = window.PULSE_DATA;
  const figures = [...document.querySelectorAll('.web-animation')];
  if (!data || !figures.length) return;

  const palette = {
    ink: '#182d32', muted: '#63767a', grid: '#dfe6e2', paper: '#f8f7f2',
    teal: '#167b71', tealSoft: 'rgba(22,123,113,.18)', rose: '#cc526f',
    blue: '#487eae', gold: '#c7862c', purple: '#8973c4', orange: '#bd7636'
  };
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const duration = 8500;
  const animations = new Map();

  const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));
  const ease = value => 1 - Math.pow(1 - clamp(value), 3);
  const phase = (progress, start, end) => ease((progress - start) / (end - start));
  const fade = (progress, start, end = start + .08) => clamp((progress - start) / (end - start));
  const lerp = (a, b, amount) => a + (b - a) * amount;

  function prepare(canvas) {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const width = 960;
    const height = 540;
    if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
      canvas.width = width * ratio;
      canvas.height = height * ratio;
    }
    const context = canvas.getContext('2d');
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.fillStyle = palette.paper;
    context.fillRect(0, 0, width, height);
    context.lineCap = 'round';
    context.lineJoin = 'round';
    return context;
  }

  function text(context, value, x, y, size = 18, color = palette.ink, align = 'left', weight = 400) {
    context.save();
    context.fillStyle = color;
    context.font = `${weight} ${size}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    context.textAlign = align;
    context.textBaseline = 'middle';
    context.fillText(value, x, y);
    context.restore();
  }

  function title(context, eyebrow, heading) {
    text(context, eyebrow.toUpperCase(), 480, 40, 13, palette.teal, 'center', 650);
    text(context, heading, 480, 76, 28, palette.ink, 'center', 600);
  }

  function linePath(context, points, color, width = 2, visible = 1, alpha = 1, dash = []) {
    const count = Math.max(2, Math.ceil(points.length * clamp(visible)));
    context.save();
    context.strokeStyle = color;
    context.globalAlpha = alpha;
    context.lineWidth = width;
    context.setLineDash(dash);
    context.beginPath();
    points.slice(0, count).forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y));
    context.stroke();
    context.restore();
  }

  function plotFrame(context, box, xLabel, yLabel) {
    const {x, y, w, h} = box;
    context.save();
    context.strokeStyle = palette.grid;
    context.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const yy = y + i * h / 4;
      context.beginPath(); context.moveTo(x, yy); context.lineTo(x + w, yy); context.stroke();
    }
    context.strokeStyle = '#a8b6b4';
    context.beginPath(); context.moveTo(x, y); context.lineTo(x, y + h); context.lineTo(x + w, y + h); context.stroke();
    text(context, xLabel, x + w / 2, y + h + 31, 13, palette.muted, 'center');
    context.translate(x - 34, y + h / 2); context.rotate(-Math.PI / 2);
    text(context, yLabel, 0, 0, 13, palette.muted, 'center');
    context.restore();
  }

  function scaledPoints(values, box, low, high, startIndex = 0) {
    return values.map((value, index) => [
      box.x + box.w * index / Math.max(1, values.length - 1),
      box.y + box.h * (1 - (value - low) / (high - low))
    ]).slice(startIndex);
  }

  function futures(context, progress) {
    title(context, 'One patient', 'Many possible futures');
    const box = {x: 105, y: 132, w: 750, h: 285};
    plotFrame(context, box, 'ICU hour', 'Heart rate');
    const publicData = data.public.hr;
    const allValues = publicData.paths.slice(0, 28).flat().filter(Number.isFinite);
    const low = Math.min(...allValues, ...publicData.recorded.filter(Number.isFinite)) - 4;
    const high = Math.max(...allValues, ...publicData.recorded.filter(Number.isFinite)) + 4;
    const observed = publicData.recorded.slice(0, 6);
    const observedPoints = observed.flatMap((value, index) => Number.isFinite(value) ? [[box.x + box.w * index / 23, box.y + box.h * (1 - (value - low) / (high - low))]] : []);
    const revealHistory = phase(progress, .02, .18);
    linePath(context, observedPoints, palette.rose, 2, revealHistory);
    observedPoints.slice(0, Math.ceil(observedPoints.length * revealHistory)).forEach(([x, y]) => {
      context.fillStyle = palette.rose; context.beginPath(); context.arc(x, y, 4, 0, Math.PI * 2); context.fill();
    });
    const pathReveal = phase(progress, .20, .72);
    const anchorHour = observed.map((value, index) => Number.isFinite(value) ? index : -1).reduce((last, index) => Math.max(last, index), 0);
    const anchorValue = observed[anchorHour];
    publicData.paths.slice(0, 28).forEach((values, index) => {
      const forecast = values.slice(5).flatMap((value, offset) => Number.isFinite(value) ? [{value, hour: offset + 5}] : []);
      const points = [[box.x + box.w * anchorHour / 23, box.y + box.h * (1 - (anchorValue - low) / (high - low))],
        ...forecast.map(({value, hour}) => [box.x + box.w * hour / 23, box.y + box.h * (1 - (value - low) / (high - low))])];
      linePath(context, points, palette.teal, index === 0 ? 2.3 : 1.1, pathReveal, index === 0 ? .72 : .22);
    });
    const branchX = box.x + box.w * 5 / 23;
    context.strokeStyle = '#9cadab'; context.setLineDash([4, 5]); context.beginPath(); context.moveTo(branchX, box.y); context.lineTo(branchX, box.y + box.h); context.stroke(); context.setLineDash([]);
    text(context, `${Math.min(28, Math.max(0, Math.round(pathReveal * 28)))} simulated futures`, 855, 112, 14, palette.teal, 'right', 600);
    if (progress > .68) text(context, 'Every path remains possible under the same recorded history.', 480, 476, 17, palette.ink, 'center', 500);
  }

  function model(context, progress) {
    title(context, 'Generate, sample, repeat', 'One hour becomes part of the next history');
    const stages = [
      {x: 75, label: 'Patient history', color: palette.rose},
      {x: 305, label: 'Covariance groups', color: palette.blue},
      {x: 535, label: 'B-spline distributions', color: palette.teal},
      {x: 765, label: 'Sample next state', color: palette.gold}
    ];
    stages.forEach((stage, index) => {
      const amount = fade(progress, .04 + index * .16, .14 + index * .16);
      context.save(); context.globalAlpha = amount;
      context.fillStyle = '#fff'; context.strokeStyle = stage.color; context.lineWidth = 2;
      context.beginPath(); context.roundRect(stage.x, 158, 150, 220, 8); context.fill(); context.stroke();
      text(context, stage.label, stage.x + 75, 400, 14, stage.color, 'center', 600);
      if (index === 0) {
        for (let row = 0; row < 6; row++) for (let col = 0; col < 8; col++) {
          context.fillStyle = (row + col) % 4 === 0 ? '#d7dfdc' : [palette.rose, palette.blue, palette.teal][row % 3];
          context.globalAlpha = amount * ((row + col) % 4 === 0 ? .35 : .75);
          context.fillRect(stage.x + 18 + col * 14, 183 + row * 25, 9, 16);
        }
      } else if (index === 1) {
        const colors = [palette.rose, palette.blue, palette.teal];
        for (let group = 0; group < 3; group++) {
          context.strokeStyle = colors[group]; context.lineWidth = 2;
          for (let row = 0; row < 2; row++) {
            context.beginPath(); context.moveTo(stage.x + 25, 208 + group * 52 + row * 12);
            context.bezierCurveTo(stage.x + 55, 185 + group * 52, stage.x + 78, 238 + group * 52, stage.x + 120, 210 + group * 52); context.stroke();
          }
        }
      } else if (index === 2) {
        for (let row = 0; row < 4; row++) {
          const points = Array.from({length: 41}, (_, i) => {
            const z = (i - 20) / 7;
            const density = Math.exp(-.5 * z * z) * (1 + .16 * row * Math.tanh(z));
            return [stage.x + 18 + i * 2.85, 335 - row * 43 - density * 31];
          });
          linePath(context, points, palette.teal, 2, 1, .8);
        }
      } else {
        const sample = phase(progress, .62, .82);
        const positions = [palette.rose, palette.blue, palette.teal, palette.gold, palette.purple];
        positions.forEach((color, row) => {
          context.fillStyle = color; context.globalAlpha = amount;
          for (let col = 0; col < 6; col++) context.fillRect(stage.x + 25 + col * 17, 190 + row * 32, 12, 20 * sample);
        });
      }
      context.restore();
      if (index < stages.length - 1) {
        const arrow = phase(progress, .13 + index * .16, .23 + index * .16);
        context.strokeStyle = '#96a8a5'; context.lineWidth = 2; context.beginPath(); context.moveTo(stage.x + 158, 267); context.lineTo(stage.x + 158 + 62 * arrow, 267); context.stroke();
      }
    });
    const loop = phase(progress, .78, .96);
    context.strokeStyle = palette.teal; context.lineWidth = 2; context.setLineDash([5, 6]);
    context.beginPath(); context.moveTo(840, 443); context.bezierCurveTo(840, 505, 150, 505, 150, 446); context.stroke(); context.setLineDash([]);
    if (loop > .05) text(context, 'Append sampled state and repeat', 480, 490, 15, palette.teal, 'center', 600);
  }

  function distributions(context, progress) {
    title(context, 'Patient-dependent uncertainty', 'A flexible shape for every history');
    const panel = data.population.hr.pooled;
    const recorded = panel.curves['Recorded measurements'];
    const spline = panel.curves['B-spline'];
    const weight = recorded.reduce((sum, value) => sum + value, 0);
    const mean = recorded.reduce((sum, value, index) => sum + value * panel.x[index], 0) / weight;
    const variance = recorded.reduce((sum, value, index) => sum + value * Math.pow(panel.x[index] - mean, 2), 0) / weight;
    const gaussian = panel.x.map(value => Math.exp(-.5 * Math.pow(value - mean, 2) / variance) / Math.sqrt(2 * Math.PI * variance));
    const boxLeft = {x: 90, y: 150, w: 330, h: 245};
    const boxRight = {x: 540, y: 150, w: 330, h: 245};
    const maximum = Math.max(...recorded, ...spline, ...gaussian) * 1.05;
    [boxLeft, boxRight].forEach(box => plotFrame(context, box, 'Heart rate', 'Density'));
    const curve = (values, box) => values.map((value, index) => [box.x + box.w * index / (values.length - 1), box.y + box.h * (1 - value / maximum)]);
    linePath(context, curve(recorded, boxLeft), palette.rose, 2.2, phase(progress, .02, .26));
    linePath(context, curve(recorded, boxRight), palette.rose, 2.2, phase(progress, .02, .26));
    linePath(context, curve(gaussian, boxLeft), palette.gold, 3, phase(progress, .22, .52));
    linePath(context, curve(spline, boxRight), palette.teal, 3, phase(progress, .42, .72));
    text(context, 'Fixed Gaussian', 255, 127, 16, palette.gold, 'center', 600);
    text(context, 'PULSE B-spline', 705, 127, 16, palette.teal, 'center', 600);
    if (progress > .70) {
      text(context, 'Symmetric', 255, 463, 15, palette.muted, 'center');
      text(context, 'Patient-specific shape', 705, 463, 15, palette.muted, 'center');
    }
  }

  function forecastScores(context, progress) {
    title(context, 'Forecasting 891 held-out patients', 'Better conditional distributions improve aggregate forecasts');
    const metricRows = data.metrics;
    const spline = metricRows.find(row => row.name.includes('B-spline'))['6'].values;
    const transformer = metricRows.find(row => row.name === 'G-Transformer')['6'].values;
    const scoreAmount = phase(progress, .05, .32);
    const scoreCards = [
      {x: 95, label: 'Vector RMSE', pulse: spline[0], baseline: transformer[0], digits: 3},
      {x: 510, label: 'CRPS', pulse: spline[3], baseline: transformer[3], digits: 4}
    ];
    scoreCards.forEach(card => {
      context.fillStyle = '#fff'; context.strokeStyle = palette.grid; context.lineWidth = 1;
      context.beginPath(); context.roundRect(card.x, 132, 355, 135, 7); context.fill(); context.stroke();
      text(context, card.label, card.x + 24, 160, 15, palette.muted, 'left', 600);
      text(context, 'G-Transformer', card.x + 24, 205, 14, palette.blue);
      text(context, card.baseline.toFixed(card.digits), card.x + 323, 205, 22, palette.blue, 'right', 600);
      text(context, 'PULSE', card.x + 24, 239, 14, palette.teal, 'left', 600);
      const shown = lerp(card.baseline, card.pulse, scoreAmount);
      text(context, shown.toFixed(card.digits), card.x + 323, 239, 24, palette.teal, 'right', 700);
    });
    const box = {x: 95, y: 320, w: 770, h: 128};
    plotFrame(context, box, 'Sampled trajectories', 'VRMSE');
    const counts = [1, 2, 4, 8, 16, 32, 64, 100];
    const conv = data.convergence['6'];
    const all = Object.values(conv).flatMap(values => counts.map(count => values[count]));
    const low = Math.min(...all) - .12;
    const high = Math.max(...all) + .12;
    const points = (name) => counts.map((count, index) => [box.x + box.w * index / 7, box.y + box.h * (1 - (conv[name][count] - low) / (high - low))]);
    const reveal = phase(progress, .35, .88);
    linePath(context, points('G-Transformer'), palette.blue, 2.4, reveal, .9);
    linePath(context, points('B-spline'), palette.teal, 3, reveal, 1);
    const index32 = 5;
    if (progress > .72) {
      const pulsePoint = points('B-spline')[index32];
      const transformerPoint = points('G-Transformer')[7];
      for (const [point, color] of [[pulsePoint, palette.teal], [transformerPoint, palette.blue]]) {
        context.fillStyle = color; context.beginPath(); context.arc(point[0], point[1], 5, 0, Math.PI * 2); context.fill();
      }
      text(context, '32 PULSE paths', pulsePoint[0] - 8, pulsePoint[1] - 18, 13, palette.teal, 'right', 600);
      text(context, '100 G-Transformer paths', transformerPoint[0], transformerPoint[1] - 18, 13, palette.blue, 'right', 600);
    }
  }

  function treatments(context, progress) {
    title(context, 'Known-effect synthetic benchmark', 'Does PULSE recover the response to treatment?');
    const synthetic = data.synthetic.map;
    const box = {x: 105, y: 138, w: 750, h: 285};
    plotFrame(context, box, 'Simulation step', 'Mean arterial pressure');
    const values = [...synthetic.reference, ...synthetic.escalation, ...synthetic.escalationModel.mean];
    const low = Math.min(...values) - 2;
    const high = Math.max(...values) + 2;
    const points = values => scaledPoints(values, box, low, high);
    const intervention = box.x + box.w * 34 / (synthetic.reference.length - 1);
    context.strokeStyle = '#9cadab'; context.setLineDash([4, 5]); context.beginPath(); context.moveTo(intervention, box.y); context.lineTo(intervention, box.y + box.h); context.stroke(); context.setLineDash([]);
    text(context, 'Treatment changes', intervention + 8, box.y + 17, 13, palette.orange);
    const historyReveal = phase(progress, .03, .24);
    const responseReveal = phase(progress, .22, .72);
    const reveal = .52 * historyReveal + .48 * responseReveal;
    linePath(context, points(synthetic.reference), palette.muted, 2.2, reveal, .82);
    linePath(context, points(synthetic.escalation), palette.orange, 2.5, reveal, .95);
    linePath(context, points(synthetic.escalationModel.mean), palette.teal, 2.5, reveal, 1, [6, 5]);
    if (progress > .70) {
      text(context, 'Simulator', 260, 466, 14, palette.orange, 'center', 600);
      text(context, 'PULSE', 480, 466, 14, palette.teal, 'center', 600);
      text(context, '+5.47 mmHg', 680, 455, 22, palette.orange, 'center', 650);
      text(context, '+5.34 mmHg', 680, 485, 22, palette.teal, 'center', 650);
    }
  }

  const renderers = {futures, model, distributions, 'forecast-scores': forecastScores, treatments};

  function render(animation, elapsed) {
    const context = prepare(animation.canvas);
    const progress = reducedMotion.matches ? 1 : clamp(elapsed / duration);
    renderers[animation.scene](context, progress);
  }

  function start(animation, restart = false) {
    if (restart) animation.elapsed = 0;
    animation.running = true;
    animation.startedAt = performance.now() - animation.elapsed;
    cancelAnimationFrame(animation.frame);
    const tick = now => {
      animation.elapsed = now - animation.startedAt;
      render(animation, animation.elapsed);
      if (animation.running && animation.elapsed < duration) animation.frame = requestAnimationFrame(tick);
      else animation.running = false;
    };
    animation.frame = requestAnimationFrame(tick);
  }

  function pause(animation) {
    animation.running = false;
    cancelAnimationFrame(animation.frame);
  }

  figures.forEach(figure => {
    const animation = {figure, canvas: figure.querySelector('canvas'), scene: figure.dataset.scene, elapsed: 0, running: false, frame: 0, seen: false};
    animations.set(figure, animation);
    figure.querySelector('.animation-replay').addEventListener('click', () => start(animation, true));
    render(animation, duration);
  });

  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        const animation = animations.get(entry.target);
        if (!entry.isIntersecting) pause(animation);
        else if (entry.intersectionRatio >= .55 && !animation.seen && !reducedMotion.matches) {
          animation.seen = true;
          start(animation, true);
        }
      });
    }, {threshold: [0, .55]});
    figures.forEach(figure => observer.observe(figure));
  }

  reducedMotion.addEventListener('change', () => {
    animations.forEach(animation => {
      pause(animation);
      render(animation, duration);
    });
  });
  addEventListener('resize', () => animations.forEach(animation => render(animation, animation.elapsed || duration)));
})();
