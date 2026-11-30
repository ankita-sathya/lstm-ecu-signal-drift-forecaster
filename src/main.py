import json

def preprocess_data(data: list) -> list:
    """Preprocess data for LSTM input."""
    return [x - y for x, y in zip(data[1:], data[:-1])]

def detect_drift(data: list, threshold: float = 0.1) -> bool:
    """Detect if there is drift in the data."""
    return any(abs(x) > threshold for x in preprocess_data(data))

def predict_drift(data: list, threshold: float = 0.1) -> str:
    """Predict if drift will occur in the next period."""
    return "Drift" if detect_drift(data, threshold) else "No Drift"

def demo() -> dict:
    """Run the demo."""
    data = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
    return {
        "data": data,
        "prediction": predict_drift(data)
    }

if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
