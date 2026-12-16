# Brain Tumor MRI Classification with a Custom CNN

This project presents a deep-learning pipeline for brain tumor MRI image classification using a custom convolutional neural network (CNN) built with TensorFlow and Keras.

The project was developed as part of a practical university lab in Biomedical Engineering. It focuses on RGB medical image classification, data preprocessing, data augmentation, CNN model training, early stopping, TensorBoard logging, and clinically relevant model evaluation.

## Medical Disclaimer

This project is an educational and research exercise. It is **not a medical device** and must **not** be used for diagnosis, treatment, or any other clinical decision. Its results have not been clinically validated.

## Project Overview

Medical image classification is an important application of artificial intelligence in healthcare. In this project, a CNN is trained to classify brain MRI images into four categories:

- glioma
- meningioma
- no tumor
- pituitary tumor

The workflow includes loading image datasets, cleaning invalid image files, applying augmentation to the training set, training a custom CNN, and evaluating the model using accuracy, precision, recall, F1-score, sensitivity, specificity, and confusion matrix.

## Why This Project Matters

In biomedical AI applications, classification performance must be evaluated carefully. Accuracy alone is not enough, especially in medical problems where false negatives can have serious clinical consequences.

This project demonstrates a practical deep-learning workflow for medical image classification and highlights the importance of sensitivity and specificity in biomedical model evaluation.

## Key Features

- Brain MRI image classification with TensorFlow and Keras
- Four-class classification: glioma, meningioma, no tumor, and pituitary tumor
- Automated dataframe creation from folder-based image datasets
- Invalid image detection and reporting
- Image resizing and pixel normalization
- Data augmentation for training images
- Custom CNN architecture
- Early stopping to reduce overfitting
- TensorBoard logging
- Model checkpointing
- Confusion matrix and classification report generation
- Sensitivity and specificity calculation for each class
- Train/test duplicate detection (exact and near-duplicate images)
- Option to remove training images that duplicate test images
- Validation split that keeps near-duplicate images together

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- Pillow
- Convolutional Neural Networks
- Medical image classification

## Dataset Notice

The original MRI dataset is not included in this repository due to file size limitations and course data-sharing restrictions.

Dataset source and license: _to be added_.

The project expects the dataset to be placed locally in the following structure:

    data/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── notumor/
    │   └── pituitary/
    └── Testing/
        ├── glioma/
        ├── meningioma/
        ├── notumor/
        └── pituitary/

The `data/` folder is not part of the repository. Create it locally.

## Dataset Summary

Number of valid images:

- Training samples: 5712
- Testing samples: 1311

The dataset folders also hold 3 empty files with a `.kpeg` extension (two in `Training`, one in `Testing`). The original notebook counted them, so it reported 5714 and 1312. The code skips empty files and files with unsupported extensions.

Training class distribution:

- notumor: 1595 images
- pituitary: 1458 images
- meningioma: 1340 images
- glioma: 1321 images

Testing class distribution:

- notumor: 405 images
- meningioma: 306 images
- glioma: 300 images
- pituitary: 300 images

## Data Leakage Between Training and Testing

The Training and Testing folders are not independent. `src/find_duplicates.py` compares every test image with every training image:

- **Exact duplicates:** decoded RGB pixels are identical.
- **Near duplicates:** the images are converted to 64×64 grayscale, and their normalized cross-correlation is at least 0.995.

Result on this dataset:

| Check | Count |
|---|---:|
| Test images with an exact pixel match in Training | 216 |
| Test images with a near-duplicate in Training (exact included) | 477 of 1311 |
| Training images that duplicate at least one test image | 806 of 5712 |
| Train/test duplicate pairs with different labels | 0 |
| Test images without any duplicate in Training | 834 of 1311 |
| Exact duplicates inside the Testing folder | 30 |
| Unique test images (one per near-duplicate group inside Testing) | 1175 |
| Near-duplicate groups inside Training (more than one image) | 388 |

About 36% of the test images (477 of 1311) also appear in Training, exactly or almost exactly. A model can score well on these images by memorizing them, so test accuracy on this split is likely too optimistic. The dataset also has no patient identifiers. Different slices from the same patient may therefore still be split across Training and Testing. Duplicate detection cannot catch that.

What the code does about it:

- Near-duplicate training images always stay in the same subset (training or validation) during the validation split.
- `--remove-test-duplicates` drops the 806 training images that duplicate a test image. The test set is never changed.

Most of the removed images are `notumor` (689 of 806; also 110 `meningioma` and 7 `pituitary`). With the option on, the `notumor` training class shrinks from 1595 to 906 images, so the training set becomes less balanced.

To run the duplicate check on its own:

    python src/find_duplicates.py --train-dir data/Training --test-dir data/Testing --output-dir results/duplicates

## Model Architecture

The implemented CNN follows this general structure:

    Conv2D
    MaxPooling2D
    Conv2D
    MaxPooling2D
    Conv2D
    MaxPooling2D
    Flatten
    Dense
    Dropout
    Dense Softmax Output

The model uses categorical cross-entropy loss and the Adamax optimizer.

## Machine-Learning Workflow

1. Load image paths and labels from folder structure
2. Verify image files and remove invalid entries
3. Find train/test duplicates and near-duplicate groups; optionally drop training images that duplicate test images
4. Split the training set into training and validation subsets, keeping near-duplicate groups together
5. Apply data augmentation to training images
6. Normalize image pixels
7. Train a custom CNN model
8. Use early stopping and model checkpointing
9. Evaluate the best checkpoint (lowest validation loss) on the test set
10. Save metrics, confusion matrix, classification report, and training curves

## Reported Results from Original Notebook (before the leakage fix)

> **These results were produced before the data-leakage fix.** The notebook trained on all training images. That included the training images that duplicate 477 of the 1311 test images, so the numbers below are probably higher than the model's real performance on unseen images. For results produced with the current code, with and without `--remove-test-duplicates`, see "Re-run Results with This Repository's Code" below.

The following results were reported in the original notebook output:

- Test accuracy: 0.9504
- Macro precision: 0.9514
- Macro recall: 0.9461
- Macro F1-score: 0.9475

Per-class sensitivity and specificity:

| Class | Sensitivity | Specificity |
|---|---:|---:|
| glioma | 0.8633 | 0.9941 |
| meningioma | 0.9379 | 0.9592 |
| notumor | 1.0000 | 0.9845 |
| pituitary | 0.9833 | 0.9960 |

Reported confusion matrix:

| True / Predicted | glioma | meningioma | notumor | pituitary |
|---|---:|---:|---:|---:|
| glioma | 259 | 38 | 2 | 1 |
| meningioma | 5 | 287 | 11 | 3 |
| notumor | 0 | 0 | 405 | 0 |
| pituitary | 1 | 3 | 1 | 295 |

Note: These numbers come from the original notebook output, which used different code and a different data split. They are kept here unchanged for reference and are not directly comparable with the re-run results below.

## Re-run Results with This Repository's Code

Both models were trained with the current code, one after the other, with identical settings: seed 20, at most 30 epochs, batch size 8, image size 128, validation share 0.10, early-stopping patience 5. Each run was evaluated on its best checkpoint (lowest validation loss). Training ran on a laptop CPU (Intel Core i5-8365U, no GPU) with the package versions in `requirements-lock.txt`.

| Run | Training images (before validation split) | Epochs run | Best epoch | Training time |
|---|---:|---:|---:|---:|
| A: all training images | 5712 | 24 (early stopping) | 19 | 28 min |
| B: `--remove-test-duplicates` | 4906 (806 removed) | 30 (maximum reached) | 25 | 31 min |

Both runs evaluate the full, unchanged test set, plus three subsets (see "Data Leakage Between Training and Testing").

**Run A: all training images**

| Test subset | Images | Accuracy | Macro F1 | Sensitivity glioma | Sensitivity meningioma | Sensitivity notumor | Sensitivity pituitary |
|---|---:|---:|---:|---:|---:|---:|---:|
| All test | 1311 | 0.9382 | 0.9356 | 0.8700 | 0.8824 | 0.9975 | 0.9833 |
| Has a duplicate in Training | 477 | 0.9644 | 0.7233 | – (no images) | 0.8532 | 0.9972 | 1.0000 |
| No duplicate in Training | 834 | 0.9233 | 0.9083 | 0.8700 | 0.8985 | 1.0000 | 0.9831 |
| Unique test images | 1175 | 0.9319 | 0.9316 | 0.8696 | 0.8810 | 0.9965 | 0.9833 |

**Run B: training images that duplicate test images removed**

| Test subset | Images | Accuracy | Macro F1 | Sensitivity glioma | Sensitivity meningioma | Sensitivity notumor | Sensitivity pituitary |
|---|---:|---:|---:|---:|---:|---:|---:|
| All test | 1311 | 0.8734 | 0.8688 | 0.8933 | 0.6503 | 0.9432 | 0.9867 |
| Has a duplicate in Training | 477 | 0.7715 | 0.3693 | – (no images) | 0.2110 | 0.9366 | 1.0000 |
| No duplicate in Training | 834 | 0.9317 | 0.9209 | 0.8933 | 0.8934 | 1.0000 | 0.9864 |
| Unique test images | 1175 | 0.8698 | 0.8656 | 0.8930 | 0.6633 | 0.9362 | 0.9867 |

No glioma test image has a duplicate in Training. In the "Has a duplicate in Training" subset, macro F1 therefore averages in a score of 0 for glioma, which pulls it down.

Confusion matrix on the full test set, run A:

| True / Predicted | glioma | meningioma | notumor | pituitary |
|---|---:|---:|---:|---:|
| glioma | 261 | 34 | 2 | 3 |
| meningioma | 7 | 270 | 26 | 3 |
| notumor | 0 | 1 | 404 | 0 |
| pituitary | 1 | 4 | 0 | 295 |

Confusion matrix on the full test set, run B:

| True / Predicted | glioma | meningioma | notumor | pituitary |
|---|---:|---:|---:|---:|
| glioma | 268 | 29 | 1 | 2 |
| meningioma | 8 | 199 | 77 | 22 |
| notumor | 3 | 8 | 382 | 12 |
| pituitary | 1 | 1 | 2 | 296 |

### How to read these results

- On the 834 test images that have no duplicate in Training, both runs score about the same: accuracy 0.9233 for A and 0.9317 for B. This subset is the best available estimate of performance on unseen images.
- Most of the drop of run B on the full test set comes from the test images that have a duplicate in Training. On that subset, accuracy falls from 0.9644 to 0.7715. Meningioma sensitivity there falls from 0.8532 to 0.2110, and run B labels 77 meningioma test images as notumor (run A: 26).
- In run A, the higher accuracy on the duplicated images (0.9644 vs 0.9233) comes mostly from the mix of classes: 363 of those 477 images are notumor. Per class, run A did not score higher on the duplicated images.

### Limitations

- **Only one seed (20) was run.** Differences of about 0.01 may be noise.
- **Run B changes several things at once,** not only the leakage:
  - training images that duplicate test images are removed;
  - the training set is smaller (4906 vs 5712 images);
  - the notumor class shrinks most (906 vs 1595 training images), so class balance changes;
  - the validation set is different, because it is drawn from a different training pool;
  - run B used all 30 epochs, while run A stopped early at epoch 24.

  So the whole difference between A and B is not necessarily caused by data leakage.
- The validation losses of A and B are not comparable, because they come from different validation sets.
- Run B reached the 30-epoch limit and might improve with more epochs. This was not tested.
- These results come from CPU-only training. Other hardware or package versions can give slightly different numbers.
- The dataset has no patient identifiers, so slices from the same patient may still be split between Training and Testing.


## Project Structure

    brain-tumor-mri-cnn-classification/
    ├── src/
    │   ├── brain_tumor_mri_cnn.py
    │   └── find_duplicates.py
    ├── README.md
    ├── requirements.txt
    ├── requirements-lock.txt
    ├── .gitignore
    └── LICENSE

## Installation

Clone the repository:

    git clone https://github.com/parastoomehrabzadeh-creator/brain-tumor-mri-cnn-classification.git
    cd brain-tumor-mri-cnn-classification

Create a virtual environment:

    python -m venv .venv

Activate the virtual environment.

On Windows:

    .venv\Scripts\activate

On macOS/Linux:

    source .venv/bin/activate

Install the dependencies:

    pip install -r requirements.txt

`requirements.txt` lists minimum versions. `requirements-lock.txt` lists the exact package versions that produced the re-run results above (Python 3.14.5, Windows, CPU only). To reproduce them exactly, install with:

    pip install -r requirements-lock.txt

## Usage

Create a `data/` folder and place the MRI dataset inside it using the expected folder structure.

Then run:

    python src/brain_tumor_mri_cnn.py

You can also specify custom paths and training settings:

    python src/brain_tumor_mri_cnn.py --train-dir data/Training --test-dir data/Testing --epochs 30 --batch-size 8 --image-size 128

To train without the training images that duplicate test images (recommended):

    python src/brain_tumor_mri_cnn.py --remove-test-duplicates

The script seeds Python, NumPy and TensorFlow (`--seed`, default 20). Some TensorFlow operations are not fully deterministic, so repeated runs can still differ slightly.

Generated outputs will be saved in these folders (created automatically):

    results/
    models/
    logs/

`results/leakage_summary.json` records how many duplicates were found and how many training images were removed.

Besides the whole test set, `metrics.json` and `results/subset_metrics.csv` report accuracy and per-class sensitivity, specificity, precision and F1 for three test subsets:

- `test_with_train_duplicate`: the 477 test images that have a duplicate in Training
- `test_without_train_duplicate`: the 834 test images without one
- `test_unique`: one image from each near-duplicate group inside Testing (1175 images)

The `test_without_train_duplicate` subset is the closest estimate of performance on unseen images.

## Evaluation Metrics

The project evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Sensitivity
- Specificity

For biomedical classification problems, sensitivity is especially important because it measures how well the model detects positive cases. Specificity is also important because it measures how well the model avoids false alarms.

The precision and recall curves logged during training are Keras metrics, micro-averaged over the one-hot outputs at a 0.5 threshold. They are not the same as the macro precision and recall reported on the test set.

## Important Note on AlexNet

The original lab task mentioned repeating the experiment with an AlexNet model. However, the uploaded notebook does not contain a completed AlexNet implementation.

For that reason, this GitHub version focuses on the completed custom CNN pipeline only. Adding AlexNet or transfer-learning models would be a useful future improvement.

## Future Improvements

Possible next steps include:

- Adding an AlexNet-inspired CNN implementation
- Comparing the custom CNN with pretrained transfer-learning models
- Adding Grad-CAM visualizations for explainability
- Adding cross-validation or repeated train/test experiments
- Adding model inference for single MRI images
- Improving class imbalance handling
- Adding a lightweight demo dataset if redistribution is allowed
- Repeating both runs with several seeds to measure run-to-run variation
- Separating the effect of leakage from the smaller, less balanced training set (for example, by removing the same number of random non-duplicate images)
- Building a test set with patient-level separation, if patient identifiers become available

## Repository Status

The code, structure, and reported outputs are prepared for GitHub portfolio presentation.

The original dataset is not included due to file size and course data-sharing restrictions.

## Author

Biomedical Engineering Master's student with interests in medical imaging, artificial intelligence, computer vision, machine learning, and medical device development.
