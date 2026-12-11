# Digit Aurora

> Private, browser-based handwritten-digit recognition with confidence-aware results.

**Live demo:** [digit-aurora.vercel.app](https://digit-aurora.vercel.app/) · **Deployment:** Vercel · **Runtime:** Next.js

## Overview

Digit Aurora classifies one digit drawn on a canvas entirely in the browser. It converts the sketch to an MNIST-compatible image, executes TensorFlow.js locally, and shows the leading prediction, alternatives, and uncertainty.

## Key features

- Pointer-friendly drawing canvas
- No image upload: model execution stays in the browser
- Crop, 20-pixel scaling, inversion, and center-of-mass alignment
- Confidence Compass: top-three probabilities and entropy-based review signal

## Architecture and model

```text
┌────────┐   ┌─────────────┐   ┌───────────┐   ┌────────────┐
│ Canvas │ → │ MNIST prep  │ → │ TF.js MLP │ → │ Confidence │
└────────┘   └─────────────┘   └───────────┘   └────────────┘
```

The production model is an MNIST MLP: `784 -> Dense(512, ReLU) -> Dense(64, ReLU) -> Dense(10, Softmax)`. The bundled TensorFlow.js model is under `public/models/`; the included Python files are learning-oriented CNN/preprocessing references.

## Workflow

1. Draw one digit.
2. The app crops the ink, scales it to fit 20×20 pixels, centers its ink mass in a 28×28 image, and inverts it to MNIST-style white ink.
3. The model returns ten probabilities.
4. The UI displays top matches and a confidence review signal.

## Evaluation and insights

The source MLP reports **98.01% MNIST test accuracy**. This is a dataset benchmark, not a guarantee for arbitrary trackpad, touchscreen, or mouse writing. The app surfaces uncertainty because unusual stroke styles can differ from MNIST.

## Tech stack

Next.js 15 · React 19 · TensorFlow.js 4 · Canvas API · Pointer Events · Vercel

## Repository structure

```text
app/                    # Next.js interface and browser inference
public/models/          # Versioned TensorFlow.js manifests and weights
train.py                # Optional local CNN-training reference
predictor.py            # Python preprocessing/uncertainty reference
```

## Installation and setup

```bash
git clone https://github.com/vaishnavihegde5/digit-aurora.git
cd digit-aurora
npm install
npm run dev
```

Open `http://localhost:3000`. Use `npm run build` followed by `npm start` for a production build.

## Inference API reference

The deployed app intentionally exposes no HTTP inference endpoint.

| Client step | Input | Output |
| --- | --- | --- |
| `prepare()` | Canvas pixels | Normalized 28×28 digit canvas |
| `model.execute(input, "out/Softmax")` | `[1, 784]` float tensor | Ten class probabilities |
| `predict()` | Current drawing | Top-three predictions and uncertainty |

## Docker deployment

```bash
docker build -t digit-aurora .
docker run --rm -p 3000:3000 digit-aurora
```

Then visit `http://localhost:3000`. The public deployment is hosted on Vercel.

## License

Licensed under the [MIT License](LICENSE).
