import { useState } from "react";

const API = import.meta.env.VITE_API_URL || "http://localhost:5000";

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [components, setComponents] = useState(3);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function onChoose(event) {
    const selected = event.target.files?.[0];
    if (!selected) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(selected.type)) {
      setError("Please choose a JPG, PNG, or WebP image.");
      return;
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  }

  async function runSegmentation() {
    if (!file) {
      setError("Please upload an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const form = new FormData();
      form.append("image", file);
      form.append("components", String(components));

      const response = await fetch(`${API}/api/segment`, {
        method: "POST",
        body: form
      });
      const data = await response.json();

      if (!response.ok) throw new Error(data.error || "Segmentation failed.");
      setResult(data);
    } catch (err) {
      setError(`${err.message} Check that the Node.js backend is running and VITE_API_URL is correct.`);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <header className="header">
        <div className="logo">GMM</div>
        <div>
          <span className="eyebrow">COMPUTER VISION PROJECT</span>
          <h1>Image Segmentation Studio</h1>
        </div>
      </header>

      <section className="hero">
        <span className="pill">Gaussian Mixture Model · Expectation Maximization</span>
        <h2>Explore image regions through unsupervised learning.</h2>
        <p>
          Upload an image and group its pixels into colour segments using a
          custom JavaScript GMM trained with the EM algorithm.
        </p>
      </section>

      <section className="control panel">
        <div className="field">
          <label htmlFor="image">1. Upload image</label>
          <input
            id="image"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={onChoose}
          />
          <small>JPG, PNG or WebP · Maximum 10 MB</small>
        </div>

        <div className="field">
          <label htmlFor="components">2. Gaussian components</label>
          <select
            id="components"
            value={components}
            onChange={event => setComponents(Number(event.target.value))}
          >
            {[2, 3, 4, 5, 6].map(number => (
              <option key={number} value={number}>{number} components</option>
            ))}
          </select>
          <small>Choose how many colour groups to model.</small>
        </div>

        <button onClick={runSegmentation} disabled={!file || loading}>
          {loading ? "Running EM training…" : "Run segmentation"}
        </button>
      </section>

      {error && <div className="error">{error}</div>}

      <section className="images">
        <article className="image-card">
          <div className="card-title"><span>01</span><h3>Original image</h3></div>
          {preview
            ? <img src={preview} alt="Original uploaded image" />
            : <div className="empty">Your uploaded image will appear here.</div>}
        </article>

        <article className="image-card">
          <div className="card-title"><span>02</span><h3>Segmented output</h3></div>
          {result
            ? <img src={result.segmentedImage} alt="GMM segmented output" />
            : <div className="empty">Your segmented result will appear here.</div>}
        </article>
      </section>

      {result && (
        <section className="metrics panel">
          <div><small>Components</small><strong>{result.components}</strong></div>
          <div><small>EM iterations</small><strong>{result.iterations}</strong></div>
          <div><small>Converged</small><strong>{result.converged ? "Yes" : "No"}</strong></div>
          <div><small>Processing time</small><strong>{result.trainingTimeMs} ms</strong></div>
          <a href={result.segmentedImage} download="gmm-segmented-image.png">
            Download PNG ↓
          </a>
        </section>
      )}

      <footer>
        <p>
          <b>Pipeline:</b> Sharp image preprocessing → RGB pixel vectors →
          GMM initialization → EM E-Step/M-Step → cluster assignment → PNG output.
        </p>
        <small>
          This is colour-based segmentation, not semantic object recognition.
          Different objects with similar colours may be grouped together.
        </small>
      </footer>
    </main>
  );
}
