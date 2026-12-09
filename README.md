# Digit Aurora

**A browser-based MNIST digit recognizer that explains when it is unsure.**

Digit Aurora pairs handwritten digit recognition with a **Confidence Compass**: the most likely digit, runner-up, entropy score, and a low-confidence warning.

## Highlights

- Interactive Next.js canvas, deployed easily on Vercel
- Bundled TensorFlow.js MNIST softmax classifier — no remote model request at inference time
- Confidence Compass: top-3 probabilities, uncertainty meter, and "needs a second look" flag
- Robustness lab: test the same digit under blur, rotation, and noise

## Quick start

```bash
npm install
npm run dev
```

## Model

The production browser app uses a bundled TensorFlow.js **MNIST MLP** (`public/models/`): 784 inputs → Dense(512, ReLU) → Dense(64, ReLU) → 10-way softmax. It is trained on MNIST, reported at 98.01% test accuracy by the source model project, and runs locally in the browser. The Python training pipeline remains included as a learning resource for training a deeper CNN locally.

This project is educational and should not be used for high-stakes handwriting decisions.

## Structure

```
app/                 # Vercel-ready Next.js interface
public/models/       # bundled TensorFlow.js MNIST model + weights
train.py             # optional local CNN training pipeline
predictor.py         # Python preprocessing and uncertainty logic
```

## License

MIT