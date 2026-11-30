from src.main import preprocess_data, detect_drift, predict_drift, demo

def test_preprocess_data():
    assert preprocess_data([100, 101, 102, 103, 104, 105, 106, 107, 108, 109]) == [1, 1, 1, 1, 1, 1, 1, 1, 1]

def test_detect_drift():
    assert detect_drift([100, 101, 102, 103, 104, 105, 106, 107, 108, 109]) == True
    assert detect_drift([100, 100, 100, 100, 100, 100, 100, 100, 100, 100], threshold=0.1) == False

def test_predict_drift():
    assert predict_drift([100, 101, 102, 103, 104, 105, 106, 107, 108, 109]) == "Drift"
    assert predict_drift([100, 100, 100, 100, 100, 100, 100, 100, 100, 100], threshold=0.1) == "No Drift"

def test_demo():
    assert demo() == {"data": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109], "prediction": "Drift"}
