# Flower Classification CNN: Fixing Overfitting with Data Augmentation

A convolutional neural network that classifies five kinds of flowers, built twice: once
plain, where it memorises the training set, and once with data augmentation and dropout,
which closes most of the gap between training and test accuracy.

## Approach

```mermaid
flowchart LR
    D["TensorFlow flowers dataset<br/>3,670 images · 5 classes"] --> P["OpenCV resize 180×180<br/>scale to 0–1"]
    P --> S["Train / test split"]
    S --> B["Baseline CNN<br/>3 conv blocks + dense"]
    S --> A["Augmented CNN<br/>flip · rotate · zoom + dropout"]
    B --> R["Compare train vs test accuracy"]
    A --> R
    style A fill:#0b5d63,color:#fff,stroke:#08454a
```

## Results (30 epochs each)

| Model | Train accuracy | Test accuracy |
|---|---|---|
| Baseline CNN | 99.9% | 67.0% |
| With augmentation + dropout(0.2) | 85.9% | **73.7%** |

The baseline overfits badly (a 33-point gap). Random flips, rotations and zooms give the
network new views of each flower every epoch, so it learns shapes instead of memorising
pixels: test accuracy rises 6.7 points and the train/test gap shrinks to about 12 points.

## Tools and technology

| Area | Technology |
|---|---|
| Deep learning | TensorFlow / Keras (`Sequential`, `Conv2D`, `MaxPooling2D`, `Dropout`) |
| Augmentation | Keras preprocessing layers: `RandomFlip`, `RandomRotation`, `RandomZoom` |
| Image handling | OpenCV, Pillow, NumPy |
| Evaluation | scikit-learn `train_test_split`, Keras `evaluate` |

## Run

```bash
pip install -r requirements.txt
jupyter notebook cnn_flower_image_classification_data_augmentations.ipynb
```

The notebook downloads the dataset (~220 MB) into `./datasets/` on first run. Reference:
the TensorFlow image classification tutorial, simplified and restructured.

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
