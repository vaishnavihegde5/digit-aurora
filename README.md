# Digit Aurora

**A handwritten-digit recognizer that explains when it is unsure.**

Digit Aurora trains a compact CNN on MNIST and pairs each prediction with a **Confidence Compass**: the most likely digit, runner-up, entropy score, and an out-of-distribution warning for drawings that do not resemble MNIST digits.

## Highlights

- CNN training pipeline with saved model and evaluation report
- Interactive Streamlit canvas for drawing digits
- Confidence Compass: top-3 probabilities, uncertainty meter, and "needs a second look" flag
- Robustness lab: test the same digit under blur, rotation, and noise

## Quick start

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python train.py --epochs 5
streamlit run app.py
```

The first training run downloads MNIST automatically. This project is educational and should not be used for high-stakes handwriting decisions.

## Structure

```
app.py       # interactive dashboard
train.py     # model training + report
predictor.py # preprocessing, prediction, uncertainty logic
```

## License

MIT
