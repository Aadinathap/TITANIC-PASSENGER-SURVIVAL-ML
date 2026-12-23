# Titanic Survival Prediction — Interactive ML & Ensemble Explorer

An interactive web application built with **React, TypeScript, and Vite** that brings the classic Titanic survival prediction problem to life. Instead of relying on static notebooks alone, this project implements a complete, client-side machine learning pipeline—allowing users to explore feature engineering, compare ensemble models, inspect training manifests, and run live survival predictions right in the browser.

---

## ✨ Key Features

* **Overview Dashboard (`OverviewView`):** High-level summary of dataset statistics, class distributions, and baseline model performance.
* **Feature Engineering Explorer (`FeaturesView`):** Deep dive into the data preprocessing pipeline, missing-value imputation, and engineered features (`src/ml/features.ts`).
* **Ensemble Model Comparison (`EnsembleView`):** Side-by-side evaluation of multiple classifiers and ensemble strategies using custom metrics (`src/ml/models.ts`, `src/ml/metrics.ts`).
* **Interactive Survival Predictor (`PredictorView`):** Real-time inference interface where you can adjust passenger attributes (class, sex, age, fare, family size, etc.) and see live survival probabilities.
* **In-Browser Training & Web Workers (`trainWorker.ts`):** Offloads model training and evaluation to a background Web Worker so the UI stays smooth and responsive.
* **Methodology & Manifest (`MethodologyView`, `ManifestView`):** Transparent documentation of the validation strategy, hyperparameters, and pre-trained model artifacts (`defaultArtifact.json`).
* **Jupyter Notebook Reference:** Includes the companion notebook (`titanic-survival-prediction-suhail-solver-v6.ipynb`) for offline reference and experimentation.

---

## 🛠️ Tech Stack

* **Frontend:** React, TypeScript, Vite
* **Machine Learning Engine:** Custom TypeScript ML pipeline (`src/ml/`), Web Workers
* **Package Manager & Runtime:** Bun / Node.js

---

## 📂 Project Structure

```text
├── public/
│   └── assets/aistudio/         # Reference Jupyter Notebook (.ipynb)
├── scripts/
│   └── train.ts                 # Standalone CLI script to train & export model artifacts
├── src/
│   ├── components/              # UI views (Overview, Features, Ensemble, Predictor, Methodology, Manifest)
│   ├── data/                    # train.csv, test.csv, and precomputed defaultArtifact.json
│   ├── ml/                      # Core ML modules (CSV parser, features, models, metrics, pipeline, worker)
│   ├── App.tsx                  # Main application layout and navigation
│   └── main.tsx                 # Entry point
├── .env.example                 # Environment variable template
├── package.json                 # Dependencies and scripts
└── vite.config.ts               # Vite configuration
```

---

## 🚀 Getting Started

### Prerequisites
* [Node.js](https://nodejs.org) (v18+) or [Bun](https://bun.sh)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   bun install
   # or: npm install
   ```

3. **Set up environment variables (if needed):**
   ```bash
   cp .env.example .env
   ```

4. **Start the development server:**
   ```bash
   bun run dev
   # or: npm run dev
   ```
   Open the local URL shown in your terminal (usually `http://localhost:5173`) to explore the app.

---

## 🧠 Retraining the Model Artifact

If you modify the feature engineering (`src/ml/features.ts`) or model architectures (`src/ml/models.ts`), you can regenerate `src/data/defaultArtifact.json` using the training script:

```bash
bun run scripts/train.ts
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
