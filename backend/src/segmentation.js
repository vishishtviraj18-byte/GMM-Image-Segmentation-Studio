const sharp = require("sharp");
const { trainGMM } = require("./gmm");

async function segmentImage(inputBuffer, componentCount) {
  const { data, info } = await sharp(inputBuffer)
    .rotate()
    .resize({
      width: 700,
      height: 700,
      fit: "inside",
      withoutEnlargement: true
    })
    .removeAlpha()
    .toColourspace("srgb")
    .raw()
    .toBuffer({ resolveWithObject: true });

  if (info.channels !== 3) {
    throw new Error("Image could not be converted to three-channel RGB.");
  }

  const pixels = new Array(info.width * info.height);
  for (let i = 0; i < pixels.length; i++) {
    const offset = i * 3;
    pixels[i] = [data[offset], data[offset + 1], data[offset + 2]];
  }

  // Fit EM on a deterministic subset to keep runtime manageable.
  const sampleLimit = 12000;
  const trainingPixels = pixels.length > sampleLimit
    ? Array.from(
        { length: sampleLimit },
        (_, i) => pixels[Math.floor(i * pixels.length / sampleLimit)]
      )
    : pixels;

  const started = performance.now();
  const model = trainGMM(trainingPixels, componentCount, 60, 1e-3);

  // Final rendering assigns every pixel to the closest learned mean RGB colour.
  // EM fitting itself uses full Gaussian probabilities and responsibilities.
  const output = Buffer.alloc(pixels.length * 3);

  for (let i = 0; i < pixels.length; i++) {
    let best = 0;
    let bestDistance = Infinity;

    for (let j = 0; j < model.components.length; j++) {
      const mean = model.components[j].mean;
      const dr = pixels[i][0] - mean[0];
      const dg = pixels[i][1] - mean[1];
      const db = pixels[i][2] - mean[2];
      const distance = dr * dr + dg * dg + db * db;

      if (distance < bestDistance) {
        bestDistance = distance;
        best = j;
      }
    }

    const mean = model.components[best].mean;
    const offset = i * 3;
    output[offset] = Math.max(0, Math.min(255, Math.round(mean[0])));
    output[offset + 1] = Math.max(0, Math.min(255, Math.round(mean[1])));
    output[offset + 2] = Math.max(0, Math.min(255, Math.round(mean[2])));
  }

  const png = await sharp(output, {
    raw: { width: info.width, height: info.height, channels: 3 }
  }).png().toBuffer();

  return {
    png,
    width: info.width,
    height: info.height,
    iterations: model.iterations,
    converged: model.converged,
    logLikelihood: Number(model.logLikelihood.toFixed(2)),
    trainingTimeMs: Number((performance.now() - started).toFixed(1))
  };
}

module.exports = { segmentImage };
