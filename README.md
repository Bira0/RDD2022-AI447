# Road Damage Detection

**AI447 - Computer Vision | Jordan University of Science and Technology**

This project compares RF-DETR Small and YOLO26n for detecting four types of road damage using the RDD2022 dataset. The two trained models are available through a Gradio web application.

## Project links

- [Live web application](https://huggingface.co/spaces/bira0/Road-Damage-Detection-AI447app)
- [Model checkpoints and training results](https://huggingface.co/bira0/RDD22_RFDETR_Checkpoints)
- [Prepared datasets](https://huggingface.co/datasets/bira0/RDD_AI_CV)

## Damage classes

| Code | Damage type |
| --- | --- |
| D00 | Longitudinal cracks |
| D10 | Transverse cracks |
| D20 | Alligator cracks |
| D40 | Potholes |

## Project files

| Folder         | Contents                                                          |
| -------------- | ----------------------------------------------------------------- |
| `Code/`        | Dataset acquisition, preprocessing, RF-DETR and YOLO26n notebooks |
| `RF-DETR/`     | Final progressive RF-DETR checkpoint, configuration and metrics   |
| `YOLO/`        | Best YOLO26n checkpoint                                           |
| `Application/` | Gradio source code, requirements and sample images                |
| `Reports/`     | Final technical report in Word and PDF formats                    |

## Running the application

The easiest way to use the system is to open the [hosted application](https://huggingface.co/spaces/bira0/Road-Damage-Detection-AI447app). No local installation or model training is required.

1. Upload a road image (JPG, JPEG, PNG or WebP), or choose a sample image.
2. Select RF-DETR Small, YOLO26n, or Compare both.
3. Adjust the confidence threshold to control which predictions are displayed.
4. View the detected damage, bounding boxes, confidence scores and per-class detection counts. The annotated images can also be downloaded.

Predictions update automatically when the image, selected model or threshold changes. Previously computed predictions are cached for the same image to reduce unnecessary GPU requests.


## Notebooks and training

The notebooks were made using Google Colab and Kaggle GPU runtimes. Package installation and training configurations are provided in the notebooks. The main experiments used the full prepared dataset.

- `01_RDD22_Acquisition.ipynb`: Downloads the original RDD2022 dataset.
- `02_preprocessPipeline.ipynb`: Explores and cleans the dataset, creates the train/validation/test splits and prepares the dataset for training.
- `sy_RFDETR.ipynb`: Contains RF-DETR training, hyperparameter experiments, progressive multi-resolution training and test evaluation.
- `sy_YOLO.ipynb`: Contains YOLO dataset conversion, training experiments and test evaluation.

To review the trained RF-DETR models, open the notebook with a GPU runtime, load the full prepared dataset in Stage 2, option (B), and keep `RUN_TRAINING = False`. The notebook retrieves the saved checkpoints and metrics instead of training again.

To repeat RF-DETR training, set `RUN_TRAINING = True` and choose a new `reproduction_folder`. Training uploads checkpoints to the configured model repository, so use a repository you have permission to write to. 

For YOLO26n, use the full prepared dataset, run the YOLO-format conversion and follow the training sections in its notebook. Update the Colab/Kaggle dataset paths and `data.yaml` to match your own environment. The saved `best.pt` can be used for evaluation without retraining.

The prepared dataset and saved checkpoints are available through the project links above. If access requires authentication, use your own authorized Hugging Face token.

## Final test results

| Model                       | Precision | Recall |  mAP50 | mAP50-95 |
| --------------------------- | --------: | -----: | -----: | -------: |
| RF-DETR Small (progressive) |    67.80% | 56.30% | 62.20% |   32.20% |
| YOLO26n (Experiment 2)      |    62.00% | 48.30% | 52.00% |   25.80% |


## Limitations

- The application supports still images, not live video.
- Both models may miss damage or produce false positives.
- The hosted application depends on an internet connection and available GPU resources.
- The models cannot determine the physical depth or severity of road damage.
