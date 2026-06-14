import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

# ==========================
# Load Dataset
# ==========================
data = pd.read_csv("student_performance.csv")

# Features and Target
X = data[["Study_Hours", "Attendance", "Previous_Marks"]]
y = data["Final_Score"]

# ==========================
# Split Dataset
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================
model = LinearRegression()
model.fit(X_train, y_train)

# ==========================
# Evaluate Model
# ==========================
y_pred = model.predict(X_test)

print("\n========== MODEL PERFORMANCE ==========")
print("R² Score:", round(r2_score(y_test, y_pred), 2))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 2))

# ==========================
# Save Model
# ==========================
with open("student_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel trained and saved successfully!")

# ==========================
# Student Prediction
# ==========================
print("\n========== STUDENT PERFORMANCE PREDICTION ==========")

study_hours = float(input("Enter Study Hours per Day: "))
attendance = float(input("Enter Attendance Percentage: "))
previous_marks = float(input("Enter Previous Marks: "))

# Create DataFrame (removes sklearn warning)
new_student = pd.DataFrame({
    "Study_Hours": [study_hours],
    "Attendance": [attendance],
    "Previous_Marks": [previous_marks]
})

prediction = model.predict(new_student)

print("\n========== RESULT ==========")
print("Predicted Final Score:", round(prediction[0], 2))

# Performance Category
if prediction[0] >= 90:
    grade = "Excellent"
elif prediction[0] >= 75:
    grade = "Good"
elif prediction[0] >= 50:
    grade = "Average"
else:
    grade = "Needs Improvement"

print("Performance Level:", grade)
