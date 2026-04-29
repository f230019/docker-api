import requests
import os

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

save_path = "data/raw/titanic.csv"
# Make sure the directory exists
os.makedirs(os.path.dirname(save_path), exist_ok=True)
# Download the dataset
response = requests.get(url)
if response.status_code == 200:
    with open(save_path, "wb") as f:
        f.write(response.content)
    print(f"Dataset downloaded successfully and saved to {save_path}")
else:
    print(f"Failed to download dataset. Status code: {response.status_code}")
