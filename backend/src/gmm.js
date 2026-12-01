// Custom Gaussian Mixture Model for 3-dimensional RGB pixel vectors.
// Model parameters (weights, means, covariances) are learned with EM:
// E-step computes responsibilities; M-step updates the parameters.

const DIM = 3;
const EPSILON = 1e-5;

function identity3(scale = 1) {
  return [[scale, 0, 0], [0, scale, 0], [0, 0, scale]];
}

function determinant3(m) {
  return (
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
  );
}

function inverse3(m) {
  const d = determinant3(m);
  if (!Number.isFinite(d) || Math.abs(d) < 1e-12) return null;
  return [
    [
      (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / d,
      (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / d,
      (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / d
    ],
    [
      (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / d,
      (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / d,
      (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / d
    ],
    [
      (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / d,
      (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / d,
      (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / d
    ]
  ];
}

function quadraticForm(x, mean, inv) {
  const d = [x[0] - mean[0], x[1] - mean[1], x[2] - mean[2]];
  let value = 0;
  for (let r = 0; r < DIM; r++) {
    for (let c = 0; c < DIM; c++) value += d[r] * inv[r][c] * d[c];
  }
  return Math.max(0, value);
}

function gaussianLogPdf(x, component) {
  const det = determinant3(component.covariance);
  const inv = inverse3(component.covariance);
  if (!inv || det <= 0) return -1e100;
  return -0.5 * (
    DIM * Math.log(2 * Math.PI) +
    Math.log(det) +
    quadraticForm(x, component.mean, inv)
  );
}

function logSumExp(values) {
  const max = Math.max(...values);
  if (!Number.isFinite(max)) return -1e100;
  let sum = 0;
  for (const value of values) sum += Math.exp(value - max);
  return max + Math.log(sum + 1e-300);
}

function initializeModel(pixels, k, rngSeed = 17) {
  // Deterministically sample observed pixel colours as initial means.
  let seed = rngSeed;
  const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  const means = [];
  for (let i = 0; i < k; i++) {
    const pixel = pixels[Math.floor(random() * pixels.length)];
    means.push([...pixel]);
  }

  // Shared initial diagonal covariance based on RGB variance.
  const average = [0, 0, 0];
  for (const pixel of pixels) {
    for (let d = 0; d < DIM; d++) average[d] += pixel[d] / pixels.length;
  }

  const variance = [0, 0, 0];
  for (const pixel of pixels) {
    for (let d = 0; d < DIM; d++) {
      variance[d] += ((pixel[d] - average[d]) ** 2) / pixels.length;
    }
  }

  const averageVariance = Math.max(
    variance.reduce((sum, value) => sum + value, 0) / 3,
    25
  );
  const covariance = identity3(averageVariance);

  return means.map(mean => ({
    weight: 1 / k,
    mean,
    covariance: covariance.map(row => [...row])
  }));
}

function expectationStep(pixels, components) {
  const responsibilities = new Array(pixels.length);
  let logLikelihood = 0;

  for (let i = 0; i < pixels.length; i++) {
    const logProbabilities = components.map(component =>
      Math.log(Math.max(component.weight, 1e-12)) + gaussianLogPdf(pixels[i], component)
    );
    const normalizer = logSumExp(logProbabilities);
    responsibilities[i] = logProbabilities.map(value => Math.exp(value - normalizer));
    logLikelihood += normalizer;
  }

  return { responsibilities, logLikelihood };
}

function maximizationStep(pixels, responsibilities, previousComponents) {
  const n = pixels.length;
  const k = previousComponents.length;
  const updated = [];

  for (let j = 0; j < k; j++) {
    let effectiveCount = 0;
    const mean = [0, 0, 0];

    for (let i = 0; i < n; i++) {
      const responsibility = responsibilities[i][j];
      effectiveCount += responsibility;
      for (let d = 0; d < DIM; d++) {
        mean[d] += responsibility * pixels[i][d];
      }
    }

    // Reinitialize a nearly empty component to an observed pixel.
    if (effectiveCount < 1e-6) {
      const fallback = pixels[(j * 997) % n];
      updated.push({
        weight: 1 / n,
        mean: [...fallback],
        covariance: identity3(400)
      });
      continue;
    }

    for (let d = 0; d < DIM; d++) mean[d] /= effectiveCount;

    const covariance = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < n; i++) {
      const responsibility = responsibilities[i][j];
      const delta = pixels[i].map((value, d) => value - mean[d]);

      for (let a = 0; a < DIM; a++) {
        for (let b = 0; b < DIM; b++) {
          covariance[a][b] += responsibility * delta[a] * delta[b] / effectiveCount;
        }
      }
    }

    // Small diagonal regularization helps avoid singular covariance matrices.
    for (let d = 0; d < DIM; d++) covariance[d][d] += EPSILON;

    updated.push({
      weight: effectiveCount / n,
      mean,
      covariance
    });
  }

  const weightSum = updated.reduce((sum, component) => sum + component.weight, 0);
  for (const component of updated) component.weight /= weightSum;
  return updated;
}

function trainGMM(pixels, k, maxIterations = 60, tolerance = 1e-3) {
  if (!pixels.length) throw new Error("No pixels were supplied.");
  if (k < 2 || k > 6) throw new Error("Choose between 2 and 6 Gaussian components.");

  let components = initializeModel(pixels, k);
  let previousLikelihood = -Infinity;
  let converged = false;
  let iterations = 0;

  for (let iteration = 0; iteration < maxIterations; iteration++) {
    const eResult = expectationStep(pixels, components);
    components = maximizationStep(pixels, eResult.responsibilities, components);

    const improvement = Math.abs(eResult.logLikelihood - previousLikelihood);
    iterations = iteration + 1;

    if (
      iteration > 0 &&
      improvement < tolerance * Math.max(1, Math.abs(previousLikelihood))
    ) {
      converged = true;
      break;
    }

    previousLikelihood = eResult.logLikelihood;
  }

  const finalExpectation = expectationStep(pixels, components);
  const labels = finalExpectation.responsibilities.map(row => {
    let best = 0;
    for (let j = 1; j < row.length; j++) {
      if (row[j] > row[best]) best = j;
    }
    return best;
  });

  return {
    components,
    labels,
    iterations,
    converged,
    logLikelihood: finalExpectation.logLikelihood
  };
}

module.exports = { trainGMM };
