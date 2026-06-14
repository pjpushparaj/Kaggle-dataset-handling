import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def create_synthetic_dataset(filename="student_marks.csv"):
    print("Step 1: Creating a synthetic student marks dataset...")
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Generate 100 samples of study hours (1 to 10 hours)
    study_hours = np.round(np.random.uniform(1.0, 10.0, 100), 1)
    
    # Generate marks based on study hours with some random noise (marks capped at 100)
    # Equation: Marks = 30 + 6.5 * Hours + Noise
    noise = np.random.normal(0, 4.5, 100)
    marks = 30 + 6.5 * study_hours + noise
    marks = np.clip(np.round(marks, 1), 0, 100)
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame({
        "Study_Hours": study_hours,
        "Marks": marks
    })
    df.to_csv(filename, index=False)
    print(f"Dataset saved to local workspace: {filename}")
    return filename

def main():
    csv_filename = "student_marks.csv"
    create_synthetic_dataset(csv_filename)
    
    # Step 2: Load using Pandas
    print("\nStep 2: Loading dataset using Pandas...")
    df = pd.read_csv(csv_filename)
    print("First 5 rows of the dataset:")
    print("-" * 30)
    print(df.head())
    print("-" * 30)
    
    # Step 3: Train-Test Split and Model Training
    print("\nStep 3: Training Linear Regression model using Scikit-learn...")
    X = df[["Study_Hours"]]
    y = df["Marks"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate model
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Training Complete.")
    print(f"Intercept (Base Score): {model.intercept_:.2f}")
    print(f"Coefficient (Slope): {model.coef_[0]:.2f} marks per study hour")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R-squared (R2) Score: {r2:.2f}")
    
    # Test Prediction
    sample_hours_val = 8.5
    sample_hours = pd.DataFrame([[sample_hours_val]], columns=["Study_Hours"])
    predicted_marks = model.predict(sample_hours)[0]
    print(f"\nPrediction for {sample_hours_val} study hours: {predicted_marks:.1f}% marks")
    
    # Step 4: Visualization
    print("\nStep 4: Creating visualization and saving to 'marks_prediction_plot.png'...")
    plt.figure(figsize=(10, 6))
    
    # Set style
    sns.set_theme(style="whitegrid")
    
    # Plot training and testing points
    plt.scatter(X_train, y_train, color="royalblue", alpha=0.7, label="Training Data")
    plt.scatter(X_test, y_test, color="darkorange", alpha=0.8, label="Testing Data")
    
    # Plot regression line
    X_range = pd.DataFrame(np.linspace(1, 10, 100), columns=["Study_Hours"])
    y_range = model.predict(X_range)
    plt.plot(X_range, y_range, color="crimson", linewidth=2.5, label="Regression Line")
    
    plt.title("Study Hours vs Student Marks (Linear Regression)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Study Hours", fontsize=12)
    plt.ylabel("Marks (%)", fontsize=12)
    plt.xlim(0, 11)
    plt.ylim(0, 105)
    plt.legend(loc="upper left")
    plt.tight_layout()
    
    plot_filename = "marks_prediction_plot.png"
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"Visualization saved successfully as '{plot_filename}'")
    
    print("\nStep 5: Upload to GitHub:")
    print("To upload this to your GitHub repo, run:")
    print("  git add student_marks.csv week2_assignment.py marks_prediction_plot.png")
    print("  git commit -m \"Add Week 2 Assignment: Student Marks ML Prediction System\"")
    print("  git push origin main")

if __name__ == "__main__":
    main()
