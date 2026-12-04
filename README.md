# iris-mlp-visualizer
IRIS_MLP_VISUALIZER

# Iris Neural Network Classifier & Interactive Visualizer

An end-to-end machine learning web application featuring a **Multi-Layer Perceptron (MLP) built from scratch in NumPy** (`4 → 8 → 3` architecture) trained on the Iris dataset, served via **FastAPI**, and paired with an interactive dark-mode SVG neural network visualizer.

**Live Demo:** `https://iris-mlp-visualizer.onrender.com/`  
**Repository:** https://github.com/sakethjanumpally07/iris-mlp-visualizer

---

## Key Features

- **From-Scratch Neural Network (`nn_model.py`):** Custom NumPy implementation of forward propagation, ReLU activation (`4 → 8`), Softmax output probabilities (`8 → 3`), multi-class cross-entropy loss, and batch gradient descent backpropagation—without deep learning frameworks.
- **Interactive SVG Network Graph:** Dynamically renders input, hidden, and output neurons alongside weighted connection edges colored by sign and scaled by magnitude.
- **Real-Time Inference & Preset Samples:** Load typical **Setosa**, **Versicolor**, or **Virginica** specimens in one click or adjust `Sepal Length`, `Sepal Width`, `Petal Length`, and `Petal Width` sliders for live predictions via `POST /predict`.
- **Forward & Backprop Animations:** Step-by-step visual signal propagation (`Input → Hidden → Output`) and simulated training updates (`Epochs` and `Cross-Entropy Loss` progression).
- **Resilient Artifact Loading:** Automatically loads exported model weights (`artifacts/iris_from_scratch_nn.joblib`) and network metadata (`artifacts/network_viz.json`), or trains a clean fallback model on startup if artifacts are absent.

---

## Architecture & Tech Stack

| Layer | Technology |
| :--- | :--- |
| **ML Engine** | Python, NumPy (from-scratch MLP), scikit-learn (dataset & preprocessing), Joblib |
| **Backend API** | FastAPI, Pydantic, Uvicorn |
| **Frontend UI** | Vanilla HTML5, CSS3, JavaScript, Inline SVG |
| **Deployment** | GitHub + Render Web Service |

---

## Project Structure

```text
iris-scratch-nn-app/
├── artifacts/
│   ├── iris_from_scratch_nn.joblib   # Trained weights & biases (optional)
│   └── network_viz.json              # Layer metadata & sample presets (optional)
├── static/
│   └── index.html                    # Dark-mode interactive visualizer UI
├── app.py                            # FastAPI routes (/, /api/meta, /predict)
├── nn_model.py                       # From-scratch NumPy NeuralNetwork class
├── requirements.txt                  # Python dependencies
└── README.md
