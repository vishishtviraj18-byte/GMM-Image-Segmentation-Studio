# GMM Image Segmentation Studio

A web application for **colour-based image segmentation** using a custom JavaScript implementation of the **Gaussian Mixture Model (GMM)** trained with the **Expectation-Maximization (EM)** algorithm.

Users can upload a JPG, PNG, or WebP image, choose between 2 and 6 Gaussian components, run segmentation, compare the original and segmented images, inspect basic model metrics, and download the result as a PNG.

> **Scope note:** This project performs unsupervised colour-based clustering. It does not semantically recognise objects such as people, cars, or animals. Different objects with similar RGB colour distributions may be assigned to the same segment.

## Features

- Upload JPG, PNG, and WebP images (up to 10 MB).
- Select 2–6 Gaussian components.
- Preprocess images and extract RGB pixel data with Sharp.
- Train a custom RGB Gaussian Mixture Model using EM.
- Display original and segmented images side by side.
- Show component count, EM iterations, convergence status, and training time.
- Download the segmented output as a PNG.

## Technology stack

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | React + Vite | User interface, image preview, controls, results |
| Backend | Node.js + Express | REST API and request handling |
| Upload handling | Multer | Receives image files in memory |
| Image processing | Sharp | Decode, rotate, resize, convert to RGB and extract pixels |
| Segmentation model | Custom JavaScript | GMM initialization and EM training |
| Output generation | Sharp | Encodes segmented RGB buffer as PNG |

No Python, Scikit-learn, or external LLM API is required.

## System architecture

```mermaid
flowchart TD
    U[User] --> UI[React + Vite Frontend]
    UI -->|Image + component count| API[Express REST API]
    API --> UP[Multer: in-memory upload]
    UP --> IMG[Sharp: decode, resize, RGB extraction]
    IMG --> PIX[RGB pixel vectors]
    PIX --> INIT[GMM initialization]
    INIT --> E[E-Step: responsibilities]
    E --> M[M-Step: update weights, means, covariance]
    M --> C{Converged or max iterations?}
    C -->|No| E
    C -->|Yes| ASSIGN[Assign pixels to learned components]
    ASSIGN --> OUT[Sharp: encode PNG]
    OUT --> API
    API -->|Segmented image + metrics| UI
    UI --> R[Display, compare and download]
```

### Component responsibilities

**1. React frontend (`frontend/`)**
- Collects the image and selected component count.
- Sends a multipart request to the backend.
- Displays the original image, segmented result, and returned metrics.
- Provides a PNG download link.

**2. Express backend (`backend/server.js`)**
- Exposes the health-check endpoint and segmentation endpoint.
- Validates the component count and receives the uploaded image.
- Calls the image-processing and segmentation service.

**3. Image preprocessing (`backend/src/segmentation.js`)**
- Uses Sharp to decode and rotate the image.
- Resizes it to fit within 700 × 700 pixels without enlarging smaller images.
- Removes alpha, converts to sRGB, and extracts raw RGB values.
- Prepares pixel vectors for the GMM engine.
- Creates the final PNG output.

**4. GMM and EM engine (`backend/src/gmm.js`)**
- Initializes Gaussian component weights, means, and covariance matrices.
- Runs the E-Step to calculate pixel responsibilities.
- Runs the M-Step to update mixture weights, means, and covariance matrices.
- Repeats the steps until the convergence condition or iteration limit is reached.
- Returns the learned model, labels, iteration count, and convergence status.

## GMM and EM methodology

Each image pixel is represented as an RGB feature vector:

[
x_i = [R_i, G_i, B_i]^T
]

The GMM models the pixel-colour distribution as a weighted mixture of (K) Gaussian distributions:

[
p(x_i) = sum_{k=1}^{K} pi_k mathcal{N}(x_i mid mu_k, Sigma_k)
]

Where:
- (K) is the number of Gaussian components selected by the user.
- (pi_k) is the mixture weight of component (k), with weights summing to 1.
- (mu_k) is the component's mean RGB vector.
- (Sigma_k) is its 3 × 3 covariance matrix.

### EM training

**Initialization**
- Initial means are selected from observed RGB pixels.
- Initial mixture weights are set equally.
- Initial covariance matrices are based on the image's RGB variance with numerical regularisation.

**E-Step — Expectation**

For each training pixel, calculate its responsibility for every Gaussian component:

[
gamma_{ik} =
rac{pi_k mathcal{N}(x_i mid mu_k,Sigma_k)}
{sum_{j=1}^{K}pi_jmathcal{N}(x_i mid mu_j,Sigma_j)}
]

The responsibility indicates how strongly component (k) explains pixel (i).

**M-Step — Maximization**

Use the responsibilities to update the parameters:

[
N_k = sum_i gamma_{ik}
]

[
mu_k = rac{1}{N_k}sum_i gamma_{ik}x_i
]

[
Sigma_k = rac{1}{N_k}sum_i gamma_{ik}(x_i-mu_k)(x_i-mu_k)^T
]

[
pi_k = rac{N_k}{N}
]

The E-Step and M-Step are repeated until the implemented convergence condition is met or the maximum number of iterations is reached.

### Final pixel colouring

After training, the current implementation assigns each processed image pixel to the component whose learned mean RGB colour has the smallest squared Euclidean distance. The pixel is then replaced by that component mean to create the colour-segmented output.

This final rendering choice is a simple approximation based on component means; it is distinct from selecting the component by maximum posterior probability.

## Project structure

```text
GMM-Image-Segmentation-Studio/
├── backend/
│   ├── src/
│   │   ├── gmm.js
│   │   └── segmentation.js
│   ├── package.json
│   └── server.js
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── style.css
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## Requirements

- Node.js 18 or newer (an active LTS release is recommended).
- npm.
- A modern web browser.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/vishishtviraj18-byte/GMM-Image-Segmentation-Studio.git
cd GMM-Image-Segmentation-Studio
```

### 2. Start the backend

Open a terminal:

```bash
cd backend
npm install
npm run dev
```

The API starts at `http://localhost:5000`.

Health check: `http://localhost:5000/api/health`

### 3. Start the frontend

Open a second terminal from the project root:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal, usually `http://localhost:5173`.

## API

### `GET /api/health`

Returns the backend health status.

Example response:

```json
{
  "status": "ok",
  "message": "Node.js GMM + EM API is running"
}
```

### `POST /api/segment`

Content type: `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `image` | File | JPG, PNG, or WebP image |
| `components` | Integer | Number of Gaussian components, from 2 to 6 |

Successful response fields:

| Field | Description |
|---|---|
| `segmentedImage` | PNG data URL containing the segmented output |
| `width`, `height` | Processed image dimensions |
| `components` | Selected Gaussian component count |
| `iterations` | Number of EM iterations performed |
| `converged` | Whether the convergence condition was reached |
| `logLikelihood` | Final training log-likelihood value |
| `trainingTimeMs` | Time spent in model training and final segmentation work |

## Implementation notes and limitations

- Images are resized to fit within 700 × 700 pixels to keep browser-based processing manageable.
- EM training uses a deterministic sample of up to 12,000 pixel vectors.
- The trained model is then used to colour all processed image pixels.
- The current model uses RGB colour features only; it does not use spatial coordinates, texture, or semantic labels.
- Initialisation and EM are implemented for learning and demonstration. Results may vary with image content and component count.
- The convergence indicator reflects the stopping condition implemented in this project; it is not a guarantee of globally optimal segmentation.
- Training time depends on image content, selected component count, and hardware.

## Testing checklist

- [ ] Backend health endpoint responds successfully.
- [ ] JPG image upload works.
- [ ] PNG image upload works.
- [ ] WebP image upload works.
- [ ] Component counts 2, 3, and 5 run successfully.
- [ ] Original and segmented previews are displayed.
- [ ] EM iteration and convergence metrics are displayed.
- [ ] Downloaded PNG opens correctly.
- [ ] Invalid file types and component counts are rejected.

## Deployment

The application can be deployed as two services:

**Backend — Render**
- Root directory: `backend`
- Build command: `npm install`
- Start command: `npm start`
- Environment variable: `FRONTEND_URL=https://YOUR-SITE.netlify.app`

**Frontend — Netlify**
- Base directory: `frontend`
- Build command: `npm run build`
- Publish directory: `dist`
- Environment variable: `VITE_API_URL=https://YOUR-BACKEND.onrender.com`

The frontend reads `VITE_API_URL` in `frontend/src/App.jsx`. The backend CORS configuration reads `FRONTEND_URL` in `backend/server.js`. Set both to the actual deployed URLs.

## Screenshots

Add screenshots of the running application to a `screenshots/` folder in the repository, then embed them here. For example:

```markdown
![Application interface](screenshots/app-interface.png)
![Segmentation result](screenshots/segmentation-result.png)
```

## Future improvements

- Add posterior-probability-based final pixel assignment.
- Add a comparison of different component counts.
- Add a log-likelihood convergence plot.
- Explore spatial features alongside RGB values.
- Add quantitative evaluation metrics and a larger test-image set.

## Author

**Vishisht Viraj**  
B.Tech, Computer Science and Engineering

## License

This project is intended for academic and educational use. Add a license file if you plan to distribute or reuse the project publicly.
