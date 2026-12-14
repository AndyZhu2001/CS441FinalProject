# CS 441 Final Project Proposal

## Section 1: Team Members

*Fill in team members' names and Illinois email addresses.*

## Section 2: Description

### Title

Predicting SPY's Next-Day Price Range Using Machine Learning

### 2a. Purpose

Our application will use historical stock market data to predict how much SPY, a fund that tracks the S&P 500 index, will fluctuate during the next trading day.

### 2b. User and Value

The intended users are individual investors who want to understand potential market fluctuations before the next trading day. After the market closes, they can use our application to see an estimated price range and compare it with recent historical patterns. This can help them understand market uncertainty without providing direct trading recommendations.

### 2c. Why Do You Want to Work on This Idea?

We are interested in financial markets and want to explore whether machine learning can identify useful patterns in historical stock prices and trading activity. We also want to investigate whether additional market indicators can improve predictions compared with simple statistical methods.

### 2d. Why ML?

Tomorrow's market fluctuations cannot be determined through a simple lookup or fixed rule. Historical averages can provide rough estimates, but the relationships between price changes, trading volume, and market conditions may be complex. Machine learning allows us to learn these relationships from historical data and test whether they improve prediction accuracy.

## Section 3: Problem Specification

### 3a. Prediction Task

Given historical SPY prices, trading activity, and market indicators available at the end of the current trading day, our model will predict the size of SPY's price fluctuations during the next trading day.

We will focus on predicting the difference between the next day's highest and lowest prices, rather than predicting whether the price will rise or fall.

### 3b. Required Performance

We aim to reduce the mean absolute prediction error by at least 5% compared with a simple historical-average baseline on our final test data. We will also compare our results with a stronger statistical baseline to determine whether machine learning provides a meaningful improvement.

### 3c. Input

Our input will consist of numerical features calculated from daily stock market data.

- **Historical price features:** Daily opening, highest, lowest, and closing prices, along with recent price changes and average price ranges over different time periods.
- **Trading activity:** Daily trading volume and measures of whether trading activity is unusually high or low.
- **Technical indicators:** Common indicators such as RSI, MACD, Bollinger Bands, and ATR, which summarize recent price trends and fluctuations.
- **Market volatility indicator:** VIX, an index that reflects market expectations of future fluctuations.

We will compare different groups of features to determine whether adding technical indicators and VIX improves the predictions.

### 3d. Output

The model will output a single nonnegative numerical value representing the predicted size of SPY's next-day trading range.

The range will be calculated from the next day's highest and lowest prices and expressed in basis points, where 100 basis points equal 1%.

The model will predict the size of the price range, not the exact highest or lowest price or the direction of price movement.

### 3e. Performance Metric

Our main metric will be Mean Absolute Error (MAE), which measures the average difference between predicted and actual price ranges.

We will also report Root Mean Squared Error (RMSE), which gives more weight to large prediction errors, and compare the percentage improvement over our baseline models.

To evaluate whether observed improvements are reliable, we will estimate confidence intervals using repeated sampling of consecutive groups of trading days, which helps preserve time-related patterns in the data.

## Section 4: Data Plan and Proposed Approach

### 4a. Training Data

We will download historical daily SPY price and trading-volume data from Yahoo Finance. We will also collect historical VIX data from publicly available financial data sources.

We plan to use data from 2005–2018 for training and 2019–2021 for validation. Data from 2022–2025 has already been examined during preliminary feasibility testing and will be treated as development data.

We will calculate the input features and next-day prediction targets ourselves. We will check for missing records, inconsistent prices, and incorrect date alignment. All preprocessing and training procedures will avoid using information from future trading days.

### 4b. Test Data

We plan to create our own independent test dataset using raw SPY market records from January through October 2026, provided these records have not been used to guide model development.

We will download the original market records and calculate the actual next-day price ranges ourselves rather than using an existing machine-learning benchmark dataset.

Before evaluating the test data, we will finalize our feature selection, model configurations, and evaluation methods. The final test results will be used to measure how well our models perform on previously unseen data, not to make further model changes.

### 4c. Approach

We will compare several approaches, starting with simple baseline methods and progressing to machine-learning models.

**Baseline methods:**

- **Historical Average:** Predict the next day's range using the average range from recent trading days.
- **HAR-style Regression:** A simple linear regression that combines recent daily, weekly, and monthly price-range information. This provides a stronger baseline than using only a single historical average.

**Machine-learning models:**

- **Ridge Regression:** A regularized linear regression model that provides a simple and interpretable comparison.
- **XGBoost:** A tree-based machine-learning model that can capture more complex relationships between input features.
- **Multilayer Perceptron (MLP):** A small neural network that can learn nonlinear patterns from historical data.

We will train the models using earlier data and select their configurations based on validation performance.

We will also compare three feature sets:

1. Historical price and trading features only.
2. Historical features combined with technical indicators.
3. Historical and technical features combined with VIX.

These comparisons will help us understand whether more complex models and additional market information improve predictions.

Our final evaluation will compare prediction errors on the same trading days to keep the comparisons fair.

