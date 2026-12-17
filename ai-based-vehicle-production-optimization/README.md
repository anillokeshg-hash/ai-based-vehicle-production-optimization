# AI-Based Vehicle Production Optimization

A base project that forecasts vehicle demand with machine learning and recommends the most profitable monthly production plan.

## How to run

1. Install Python 3.9 or newer.
2. Open a terminal in the project folder.
3. Install the libraries: `pip install -r requirements.txt`
4. Run: `python vehicle_optimizer.py`

## Files

| File | Purpose |
|---|---|
| vehicle_optimizer.py | Forecasting, optimization and report |
| sales_history.csv | 48 months of sales per model (synthetic) |
| vehicles.csv | Profit and resources needed per vehicle |
| resources.csv | Resources available in one month |
| make_data.py | Recreates the sample sales history |
| production_plan.csv | Output, created when you run the program |

## How it works

1. **Forecasting (AI part):** linear regression learns the trend and yearly season of each model. The last 6 months are held back to measure the error, which is compared with a naive "same as last month" guess.
2. **Optimization:** integer linear programming chooses whole vehicle numbers that give the highest profit without exceeding forecast demand or any resource. This is mathematical optimization, not machine learning.

## Limitations

The data is made up, so results only demonstrate the method. The test errors will look good because the data follows the same kind of pattern the model assumes. Use real sales data before drawing conclusions.

## Possible extensions

Dashboard (Streamlit), inventory carried between months, machine breakdown prediction, other forecasting models.
