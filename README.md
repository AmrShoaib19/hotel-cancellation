# Hotel Booking Cancellation Risk

Predicts, at the moment a booking is made, how likely it is to be cancelled, and explains why. The output is meant to help reservation staff decide when to ask for a deposit or send a reminder.

## Files
| File | What it is |
|---|---|
| `Hotel_Cancellation_ML_Project.ipynb` | Full workflow: problem, cleaning, EDA, preprocessing, 3 models + tuning, evaluation, XAI, saving |
| `features.py` | Input column lists and the 4 engineered features, shared by the notebook and the app |
| `app.py` | Streamlit app for staff |
| `models/cancellation_model.joblib` | Saved fitted pipeline + metadata (created by the notebook) |
| `data/hotels.csv` | Dataset |
| `requirements.txt` | Package versions |

## Dataset
*Hotel Booking Demand*: Antonio, Almeida & Nunes (2019), *Data in Brief* 22:41–49, doi:10.1016/j.dib.2018.11.126. Licence CC BY 4.0. It holds 119,390 bookings from two Portuguese hotels, with arrivals from July 2015 to August 2017. The copy used here comes from the TidyTuesday mirror:
`https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv`

## Run locally
```
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace Hotel_Cancellation_ML_Project.ipynb   # optional: retrains the model (~15 min)
python -m streamlit run app.py
```
Then open http://localhost:8501.

**Demo:** use the defaults (City Hotel, 60 days ahead, Online TA, No Deposit), then:
- change *Deposit* to *Non Refund* and watch the risk jump;
- set *Special requests* to 2 and watch it drop;
- enter 5000 days of lead time to see the validation error.

## Deploy online (public link)
1. Push this folder to a public GitHub repository. Include `models/`, `data/` is optional.
2. Go to share.streamlit.io, sign in with GitHub, choose **New app**, pick the repository and set the main file to `app.py`.
3. Under advanced settings, choose a Python version that supports the versions in `requirements.txt`. The model file must be loaded with the same scikit-learn version it was saved with.

## Limitations
- Only two hotels, in one country, over 2015–2017.
- About 32k duplicate-looking rows are kept because the data has no booking ID.
- The *Non Refund* deposit pattern (≈99% cancelled) is specific to this data.
- The scores are not calibrated probabilities.
- The explanations are one-feature sensitivity checks, not causal effects.
- The tool supports staff decisions; it does not replace them.
