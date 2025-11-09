```markdown
# CourtVision: Predicting NBA Draft Success Using Collegiate Player Tracking Data

## Overview

This project aims to predict the likelihood of an NBA player's draft success based on their college statistics and novel player tracking data. By leveraging machine learning algorithms and comprehensive player performance metrics, we strive to provide a more accurate and data-driven approach to NBA draft prospect evaluation. This project falls under the topic of Sports Analytics, specifically focusing on analyzing player performance data to identify promising talent.

## How to Run

To execute this project, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd CourtVision
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the main script:**
    ```bash
    python main.py
    ```

## Example Output

The `main.py` script will generate a prediction for each player in the dataset, estimating the probability of their NBA draft success. The output will typically include a player ID, their name, and their predicted success probability, formatted in a table or similar structured output.  The exact format may vary depending on the model and output configuration defined in `main.py`.  For example:

```
Player ID | Player Name        | Predicted Success Probability
----------|--------------------|---------------------------------
123       | John Smith          | 0.75
456       | Jane Doe           | 0.42
789       | Robert Jones       | 0.88
...
```
```