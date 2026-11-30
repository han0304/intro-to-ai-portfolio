# Introduction to Artificial Intelligence — Coursework & Applied AI Portfolio

A curated portfolio of applied machine learning and deep learning projects developed for the *Introduction to Artificial Intelligence* course. Building upon course-provided starter pipelines and reference templates, each project demonstrates end-to-end experimentation, hyperparameter/training iteration, quantitative evaluation, and interactive web deployment.

---

## Live Interactive Demos

| Project | Task | Framework / Architecture | Live Demo |
| :--- | :--- | :--- | :--- |
| **Skin Lesion Classification** | Multi-class dermoscopic image classification (HAM10000) | PyTorch, fastai, ResNet34, Gradio | [Hugging Face Space](https://huggingface.co/spaces/han1624/skin-cancer-detection) |
| **Playing Card Suit Detection** | Real-time object detection (`clubs`, `diamonds`, `hearts`, `spades`) | PyTorch, YOLOv7, Gradio | [Hugging Face Space](https://huggingface.co/spaces/han1624/poker-card) |
| **Pixel Farmer (Apple Catcher)** | AI-assisted browser mini-game prototype | Google AI Studio (Vibe Coding) | *See report in `05-pixel-farmer-game/`* |

---

## Repository Structure

```text
.
├── 01-skin-lesion-classification/   # ResNet34 dermoscopic image classification & Gradio app
├── 02-playing-card-detection/       # YOLOv7 playing card suit detection & inference
├── 03-neural-style-transfer/        # VGG19-based neural style transfer experiments
├── 04-breast-cancer-prediction/     # Tabular machine learning classification analysis
├── 05-pixel-farmer-game/            # AI-assisted rapid prototyping documentation
├── .gitignore
└── README.md

---

##Project Summaries

```text

1. Skin Lesion Image Classification (01-skin-lesion-classification/)
Objective: Classify dermoscopic skin lesion images into diagnostic categories based on the HAM10000 dataset (aligned with UN SDG 3: Good Health and Well-Being).

Methodology & Modifications: Adapted the course fastai v2 workflow (Step1–Step4 reference notebooks) into a multi-stage fine-tuning pipeline (skin_lesion_classification.ipynb) using a ResNet34 backbone. Added class-specific ROC curve plotting and AUC evaluation (roc_auc_curve.png), and built a standalone torchvision + Gradio inference app (app.py) deployed on Hugging Face Spaces.

Key Artifacts:

skin_lesion_classification.ipynb — Main training, multi-stage evaluation, and analysis notebook.

app.py — Gradio web inference application.

assignment1_skin_lesion_report.pdf — Full experimental report.

Disclaimer: Developed strictly for academic coursework and portfolio demonstration; not intended for clinical or medical diagnosis.

2. Playing Card Suit Object Detection (02-playing-card-detection/)
Objective: Detect and localize playing card suits (clubs, diamonds, hearts, spades) in images and video streams.

Methodology & Modifications: Customized the YOLOv7 training and inference workflow (Step2_demo_yolo_v7.ipynb, 3_yolo_inference.ipynb) on a custom playing card dataset, evaluated bounding-box detection performance (detection_result.png), and deployed an interactive confidence-adjustable demo on Hugging Face Spaces.

Key Artifacts:

Step2_demo_yolo_v7.ipynb & 3_yolo_inference.ipynb — Model training and inference notebooks.

assignment2_playing_card_detection_report.pdf — Project report documenting dataset preparation, training configuration, and detection results.

3. Neural Style Transfer (03-neural-style-transfer/)
Objective: Synthesize artistic images by combining the content representation of a photograph (sf.jpg) with the visual style of Van Gogh's The Starry Night (starry_night.jpeg).

Methodology & Modifications: Implemented perceptual content and Gram-matrix style loss optimization using a pretrained VGG19 feature extractor (neural_style_transfer.ipynb), comparing visual convergence across optimization steps at iteration 900 (combination_image_at_iteration_900.png) and iteration 2000 (combination_image_at_iteration_2000.png).

4. Breast Cancer Prediction Analysis (04-breast-cancer-prediction/)
Objective: Predict benign vs. malignant breast tumors from structured clinical features.

Methodology & Modifications: Performed exploratory data analysis, feature preprocessing, model training, and classification metric evaluation on tabular diagnostic data (breast_cancer_prediction.ipynb), complementing the computer vision projects above with structured data modeling.

5. Pixel Farmer — AI-Assisted Game Prototyping (05-pixel-farmer-game/)
Objective: Rapidly prototype a playable pixel-art apple-catching browser mini-game using natural language prompting ("Vibe Coding").

Methodology: Utilized Google AI Studio to iteratively generate, refine, and debug game mechanics, collision logic, and pixel-art styling through structured prompt engineering. See NOTES.md and pixel_farmer_vibe_coding_report.pdf for design notes and workflow documentation.

Attribution & Academic Integrity
Starter notebooks and baseline training templates were provided as part of the Introduction to Artificial Intelligence curriculum. All subsequent experimental tuning, evaluation visualizations, Gradio web interfaces, Hugging Face Space deployments, and technical reports were implemented and documented by the author.
