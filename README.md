# GenAI PR 1: Prompt Lab

A Gemini-powered Streamlit app with a feedback loop, plus a study of prompting
techniques and sampling parameters.

**Name:** ______  **GRID:** ______  **Video:** (add link)

## Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```
1. Get a free key at https://aistudio.google.com/apikey
2. Put it in `.env` after `GEMINI_API_KEY=`
3. Put Kaggle `Tweets.csv` in `data/`
4. `jupyter notebook GenAI_PR1.ipynb` then Restart & Run All
5. `streamlit run app.py`
6. HTML export: `jupyter nbconvert --to html GenAI_PR1.ipynb`

## Model
`gemini-3.5-flash-lite` (checked 2026-12-30). Comparison: `gemini-3.1-flash-lite`.

## Results
(Paste tables from `results/` after running the notebook.)

## Tool summary
(Your comparison and one verified failure.)

## Blueprint and Gem / skill outcome
(Pass/fail from your tests.)

## Screenshots
(Add images from `screenshots/`.)

## AI-use declaration
I used Claude (Anthropic) to generate the starter code, the notebook structure and
draft explanations. I ran the experiments, checked the outputs and rewrote the
explanations myself. (Edit this so it is true.)
