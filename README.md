# YouTube Video Category Classification

This mini project predicts a YouTube video's category from its title, tags, and description. It uses the US portion of Kaggle's Trending YouTube Video Statistics dataset.

## Included files

- `Mini_Project_Report_Final.docx`: project report.
- `train_model.py`: data cleaning, feature creation, grouped cross-validation, tuning, evaluation, plots, and model export.
- `app.py`: Streamlit interface for entering video text and viewing predicted categories.
- `data/`: the CSV and JSON files used by the project.
- `results/`: fitted model, data audit, evaluation tables, plots, and confusion matrix.

## Run the analysis

Use Python 3.10 or later. From this folder, install the listed packages and run:

```bash
python -m pip install -r requirements.txt
python train_model.py
```

The training script saves metrics, plots, and a model in `results/`.

## Run the interactive application

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens a local web page. Enter a title, tags, or description and select **Predict category**. Scores shown for the top three categories are relative classifier scores, not calibrated probabilities.

## Project definition and evaluation

The target is `category_id`. The input combines `title`, `tags`, and `description`; view counts and other engagement measurements are excluded. Repeated daily rows are reduced to one first-trending record per video. The split and cross-validation keep each channel entirely within one fold. Categories with fewer than 20 videos are excluded from model fitting because their sample counts are too small for a useful grouped evaluation.

The project compares Random Forest with Extra Trees using TF-IDF text features. Neither algorithm appears in the available lab files. The held-out test set contains channels unseen during training. See the report for results and limitations.

## Data source

Kaggle: [Trending YouTube Video Statistics](https://www.kaggle.com/datasets/datasnaek/youtube-new)
