import mediapipe
print(f"Mediapipe file: {mediapipe.__file__}")
print(f"Mediapipe dir: {dir(mediapipe)}")
try:
    import mediapipe.python.solutions
    print("mediapipe.python.solutions imported successfully")
except ImportError as e:
    print(f"Error importing mediapipe.python.solutions: {e}")

try:
    print(f"mediapipe.solutions: {mediapipe.solutions}")
except AttributeError:
    print("mediapipe.solutions not found")
