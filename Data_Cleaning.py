## import the necessary Libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


## Load the dataset

df = pd.read_csv("single_genre_artists.csv",encoding = "utf-8")

## Data Preprocessing Step

df.describe()

## No Null & Dupliacte value found

df.isna().sum()
df.duplicated().sum()
df.shape

for col in df.columns:
 
