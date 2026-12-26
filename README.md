# Road Damage Detection

Computer Vision Project - AI447

## Project Overview

This project focuses on automatic road damage detection using deep
learning. Two object detection architectures, YOLO26 and RF-DETR,
are trained and evaluated to compare their detection performance
and computational efficiency.

## Dataset

The project uses the RDD2022 dataset, containing road images
collected from six countries.

After data cleaning and preparation, the full dataset contains
30,944 images divided into training, validation and test sets.

| Split | Images |
|---|---:|
| Training | 21,659 |
| Validation | 4,663 |
| Testing | 4,622 |
| Total | 30,944 |

### Damage Categories

| Class | Damage Type |
|---|---|
| D00 | Longitudinal cracks |
| D10 | Transverse cracks |
| D20 | Alligator cracks |
| D40 | Potholes |

## Models

- YOLO26 Nano
- RF-DETR Small

Both architectures are fine-tuned using pretrained weights.
Multiple hyperparameter configurations are tested to select
the best-performing model for each architecture.

## Project Structure

- Dataset preparation and exploratory data analysis
- RF-DETR training and evaluation
- YOLO26 training and evaluation
- Architecture comparison
- Streamlit application

## Evaluation Metrics

- mAP50
- mAP50–95
- Precision, Recall and F1-score
- Per-class Average Precision
- Model size and parameter count
- Inference speed and training duration

## Tools and Libraries

Python, PyTorch, RF-DETR, Ultralytics, Supervision,
Pandas, NumPy, Seaborn, Matplotlib and Hugging Face.

## Dataset and Checkpoints

The prepared dataset and trained model checkpoints are stored
on Hugging Face to avoid repeating data preparation and training.

[Prepared Dataset](https://huggingface.co/datasets/bira0/RDD_AI_CV)

## Running the Project

The training notebooks are designed to run in Google Colab or
Kaggle using GPU acceleration.

