# Explainable AI for Chest X-ray Diagnosis

**A quantitative evaluation of Grad-CAM and SHAP interpretability in a convolutional neural network classifier**

Final-year project for CPS6001, BSc Computer Science.
Student: Vinayak Singhal (Regnum 2411066)

> **Research prototype.** This software is for a university project only. It is not a medical device and must not be used to make decisions about real patients.

## What this project is about

AI models can predict diseases from chest X-rays, but they work like a black box. Methods such as Grad-CAM and SHAP draw a heat map that shows which parts of the image the model used. These heat maps are widely used but rarely checked with numbers.

This project trains a ResNet-50 classifier on the NIH ChestX-ray14 dataset, creates Grad-CAM and SHAP explanations, and measures how good they are in two ways:

1. **IoU**: how much the highlighted area overlaps the box a radiologist drew (the dataset has 880 such images).
2. **Deletion / insertion**: whether hiding or adding the highlighted pixels changes the model's confidence the way an honest explanation should.

Research questions:

1. Do the highlighted areas match what the model really used to make its decision?
2. How do Grad-CAM and SHAP compare on accuracy of location, consistency and speed?

## Project status (updated 4 December 2026)

| Part | Status |
|---|---|
| Proposal, literature review, Scrum plan, logbook | Done (see `docs/`) |
| Requirements and system design | First draft (see `docs/`) |
| Dataset downloaded | Done |
| Prototype: ResNet-50 classifier and Grad-CAM | In progress (Sprint 1) |
| Full training run | Planned: Sprint 2 and 3 |
| SHAP | Planned: Sprint 4 |
| IoU and deletion/insertion evaluation at full scale, tests | Planned: Sprint 5 |
| Demo app, documentation, dissertation | Planned: Sprints 6 to 8 |

The project follows an eight-sprint Scrum plan from 23 November 2026 to 7 May 2027. See `docs/Scrum_Plan.pdf`.

## Folder layout

```
docs/                 proposal-related documents, Scrum plan, logbook, requirements and design
docs/presentation/    mid-project presentation slides and script
demo/                 prototype code (data preparation, training, Grad-CAM, evaluation, small web demo)
requirements.txt      Python packages
```

## How to run the prototype

You need Python 3.10 or newer, an NVIDIA GPU is strongly recommended (or use Google Colab).

1. **Install PyTorch** with CUDA from <https://pytorch.org> (choose your system and copy the command), then install the rest:
   ```
   pip install -r requirements.txt
   ```
2. **Download the dataset.** The NIH ChestX-ray14 images and label files are not stored in this repository because they are very large. Source: NIH Clinical Center, Wang et al. (2017), "ChestX-ray8".
3. **Prepare a small subset** (run once, a few minutes):
   ```
   cd demo
   python prepare_subset.py --data_dir "<folder with the NIH data>" --out nih_cache_224.npz
   ```
4. **Train and evaluate:** open `demo/XAI_Prototype.ipynb` (Jupyter, VS Code or Google Colab) and run the cells from top to bottom. Pictures and `results.json` are saved in `demo/outputs/`.
5. **Optional web demo** (after training):
   ```
   pip install streamlit
   streamlit run app.py
   ```

## Main files in `demo/`

| File | What it does |
|---|---|
| `prepare_subset.py` | Picks a patient-safe subset of the dataset and shrinks it into one small file |
| `xai_pipeline.py` | Training, Grad-CAM, IoU, deletion/insertion and the plotting functions |
| `XAI_Prototype.ipynb` | Runs the whole prototype step by step |
| `app.py` | Small Streamlit page: upload an X-ray, see the prediction and Grad-CAM heat map |

## Data and ethics

* Dataset: NIH ChestX-ray14 (112,120 frontal chest X-rays, 14 labels). The labels were created by text-mining radiology reports, so some are wrong.
* The 880 images that have radiologist boxes are kept out of training and used only for evaluation.
* The system gives no treatment advice and is not intended for clinical use.
