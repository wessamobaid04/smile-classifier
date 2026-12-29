# Smile Classifier

Compares two image classifiers on the same task, smiling or not smiling:

1. a CNN trained from scratch
2. MobileNetV2 with transfer learning, then fine-tuning of its last 30 layers

## Data

The code is written for a CelebA-style folder, but **these results use generated face drawings, not real CelebA photos**. If no dataset is found, the program draws 1,000 faces: 700 for training, 200 for validation and 100 for testing.

## Results

100 test images, 50 per class:

| Model | Accuracy | Precision | Recall | F1 | AUC |
| --- | --- | --- | --- | --- | --- |
| CNN from scratch | 0.60 | 1.00 | 0.20 | 0.33 | 0.88 |
| MobileNetV2 | 0.92 | 0.86 | 1.00 | 0.93 | 1.00 |

![Model comparison](results/model_comparison.png)
![Confusion matrices](results/confusion_matrices.png)

The test set is small and results change between runs: in another saved run MobileNetV2 reached 0.76 and the CNN 0.56. Transfer learning was ahead both times. The models are not expected to work well on real photos.

## Stack

Python, TensorFlow/Keras, OpenCV, scikit-learn, Matplotlib

## Run it

```bash
pip install -r requirements.txt
python main.py
```

The program asks for an image, or uses a demo drawing if you cancel. It then builds the dataset, trains both models, and writes charts to `results/` and models to `saved_models/`. It also runs on Google Colab.
