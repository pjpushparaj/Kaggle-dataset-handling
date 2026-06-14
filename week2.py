import os
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub

def main():
    print("Step 1: Downloading dataset from Kaggle...")
    # Download the classic Iris dataset from Kaggle using kagglehub
    try:
        download_path = kagglehub.dataset_download("uciml/iris")
        print(f"Dataset downloaded to cache: {download_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return

    # Find the Iris.csv file in the downloaded folder
    csv_source = os.path.join(download_path, "Iris.csv")
    csv_destination = "Iris.csv"

    # Step 2: Copy to local workspace and load using Pandas
    if os.path.exists(csv_source):
        shutil.copy(csv_source, csv_destination)
        print(f"Copied dataset to local workspace: {csv_destination}")
    else:
        print(f"Error: Iris.csv not found in download path.")
        return

    print("\nStep 2: Loading dataset using Pandas...")
    df = pd.read_csv(csv_destination)

    # Step 3: Display first rows
    print("\nStep 3: Displaying the first row of the dataset:")
    print("-" * 60)
    print(df.head(1))
    print("-" * 60)

    # Step 4: Plot a graph
    print("\nStep 4: Plotting a graph and saving it to 'iris_plot.png'...")
    plt.figure(figsize=(10, 6))
    
    # Use seaborn to create a beautiful scatter plot
    sns.set_theme(style="whitegrid")
    sns.scatterplot(
        data=df, 
        x="SepalLengthCm", 
        y="SepalWidthCm", 
        hue="Species", 
        palette="viridis",
        s=80,
        alpha=0.8
    )
    
    plt.title("Iris Dataset: Sepal Length vs Sepal Width", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Sepal Length (cm)", fontsize=12)
    plt.ylabel("Sepal Width (cm)", fontsize=12)
    plt.legend(title="Species", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    # Save the plot
    plot_filename = "iris_plot.png"
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"Graph successfully plotted and saved as '{plot_filename}'")

    print("\nStep 5: Setup for GitHub Upload:")
    print("To upload this to GitHub, run the following commands in your terminal:")
    print("  git add week2.py Iris.csv iris_plot.png")
    print("  git commit -m \"Add Week 2 Mini Task: Kaggle Iris dataset, Pandas load, and plot\"")
    print("  git branch -M main")
    print("  git remote add origin <your-github-repo-url>")
    print("  git push -u origin main")

if __name__ == "__main__":
    main()
