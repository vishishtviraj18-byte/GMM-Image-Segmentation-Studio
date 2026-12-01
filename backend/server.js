const express = require("express");
const cors = require("cors");
const multer = require("multer");
const { segmentImage } = require("./src/segmentation");

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const allowed = ["image/jpeg", "image/png", "image/webp"];
    const valid = allowed.includes(file.mimetype);
    cb(valid ? null : new Error("Upload a JPG, PNG, or WebP image."), valid);
  }
});

app.use(cors({
  origin: ["http://localhost:5173", process.env.FRONTEND_URL].filter(Boolean)
}));

app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", message: "Node.js GMM + EM API is running" });
});

app.post("/api/segment", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: "Please upload an image." });
    }

    const components = Number(req.body.components || 3);
    if (!Number.isInteger(components) || components < 2 || components > 6) {
      return res.status(400).json({ error: "Choose between 2 and 6 Gaussian components." });
    }

    const result = await segmentImage(req.file.buffer, components);
    res.json({
      segmentedImage: `data:image/png;base64,${result.png.toString("base64")}`,
      width: result.width,
      height: result.height,
      components,
      iterations: result.iterations,
      converged: result.converged,
      logLikelihood: result.logLikelihood,
      trainingTimeMs: result.trainingTimeMs
    });
  } catch (error) {
    res.status(400).json({ error: error.message || "Image processing failed." });
  }
});

app.use((error, _req, res, _next) => {
  res.status(400).json({ error: error.message || "Request failed." });
});

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => console.log(`GMM API listening at http://localhost:${PORT}`));
