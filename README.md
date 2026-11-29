# Chord Predictor

This project implements dataset inspection/preparation, MobileNetV2 training,
held-out evaluation, marker tracking, live webcam prediction, and own-data
capture/fine-tuning.

## Dataset findings

The supplied archive is expected at `../archive` relative to this project. It
contains class folders under `training_data/train/` and `training_data/val/`,
plus an independent `test_data/<source>/<class>/` tree. Existing train/val
membership is preserved. The test-source subfolders are flattened by class
into the project test split; there are no annotation files or bounding boxes.

## Setup

Python 3.11 is used for the virtual environment. On Apple Silicon, PyTorch uses
MPS when available and otherwise falls back to CPU.

```bash
cd chord-predictor
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Prepare and inspect data

```bash
python prepare_data.py --source ../archive
```

This reports file types, annotation presence, image dimensions, and per-class
counts; writes deterministic 5×5 sample sheets to `outputs/samples_<class>.png`;
and copies the existing split membership to `data/{train,val,test}/<class>/`.
The 218 source-nested test images are kept out of training and validation.

## Train

```bash
python train.py
```

The model uses ImageNet-pretrained MobileNetV2, 3 frozen-backbone epochs, then
up to 12 epochs with the final five feature blocks unfrozen. Adam, cross-entropy,
validation-loss early stopping, conditional class weighting, and augmentation
without horizontal flips are used. Fretboard crops are resized proportionally
and letterboxed to 224×224 so chord geometry is not stretched. The best
validation-loss checkpoint and class order are saved to
`models/chord_model.pt`.

## Evaluate

```bash
python evaluate.py
```

Evaluation defaults to the independent test split. It prints per-class
precision/recall/F1, saves `outputs/classification_report_test.txt` and
`outputs/confusion_matrix_test.png`, and copies the 10 most confidently
misclassified images plus a CSV listing into `outputs/errors/`. Use
`--split val` to inspect validation performance instead.

## Webcam tracker

Place one colored sticker near the nut and another near the body end of the
fretboard. Click-calibration creates `config/marker_calibration.json`.

```bash
python tracker.py
python tracker.py --compare
```

Press `0` or `1`, then click a pixel of the corresponding sticker. Press `ESC`
to quit.

## Live prediction

```bash
python predict.py
python predict.py --camera 1
```

Enable camera access for Terminal/Cursor under **System Settings > Privacy &
Security > Camera** if macOS reports an empty or inaccessible camera.

## Capture own guitar data

Mount the guitar consistently and calibrate both markers before collecting.
Press `SPACE` to toggle recording and `ESC` to quit.

```bash
python collect_data.py --chord C --every 5
python collect_data.py --chord D --every 5
python collect_data.py --chord Em --every 5
python collect_data.py --chord F --every 5
python collect_data.py --chord G --every 5
```

Images are saved below `data_own/<chord>/`.

## Fine-tune with own data

```bash
python train.py --finetune --own-repeat 5
```

This loads `models/chord_model.pt`, combines public and own crops, and
oversamples each own crop 5x in the training sampler.
