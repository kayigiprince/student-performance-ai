# Dataset: [Study_Hours_Per_Week, Continuous_Assessment_Avg, Final_NESA_Score]
training_data = [
    (10, 65, 68),
    (15, 72, 75),
    (20, 80, 83),
    (25, 85, 89),
    (30, 90, 94),
    (35, 95, 97),
    (12, 68, 70),
    (28, 88, 92),
]

def train_linear_model(data):
    """Trains a multiple linear regression model using Gradient Descent."""
    w1, w2, b = 0.0, 0.0, 0.0
    learning_rate = 0.0001
    epochs = 50000
    n = len(data)

    for _ in range(epochs):
        dw1, dw2, db = 0.0, 0.0, 0.0
        for hours, ca_score, actual in data:
            pred = w1 * hours + w2 * ca_score + b
            error = pred - actual
            dw1 += (2 / n) * error * hours
            dw2 += (2 / n) * error * ca_score
            db += (2 / n) * error

        w1 -= learning_rate * dw1
        w2 -= learning_rate * dw2
        b -= learning_rate * db

    return w1, w2, b

def main():
    print("=== Rwanda TVET NESA Score Predictor (AI Model) ===")
    w1, w2, b = train_linear_model(training_data)

    try:
        hours = float(input("Enter weekly study hours (e.g., 25): "))
        ca = float(input("Enter school continuous assessment average % (e.g., 90): "))
        predicted_score = min(100.0, max(0.0, w1 * hours + w2 * ca + b))
        print(f"\nPredicted NESA Final Score: {predicted_score:.2f}%")
        if predicted_score >= 85:
            print("Status: Strong candidate for UAE Top Tier Scholarships!")
        else:
            print("Status: Keep pushing study hours to reach 85%+ target.")
    except ValueError:
        print("Invalid input. Please enter numeric values.")

if __name__ == "__main__":
    main()
