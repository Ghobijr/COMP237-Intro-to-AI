import pandas as pd
import os
from preprocessing import prepare_data
from classifier import classify_data

#1) Load the data into a pandas data frame
path = os.path.dirname(os.path.abspath(__file__))
filename = "Youtube02-KatyPerry.csv"
fullpath = os.path.join(path, filename)

data = pd.read_csv(fullpath)

###############################################
#2) Data Exploration and Presentation

#Column Names
print("\nColumn Names:\n",data.columns)

#First 5 Rows
print("\nFirst Five Rows:\n",data.head().to_string(max_colwidth=40, justify='left'))

#Data Shape
print("\nDimensions of Data:\n",data.shape)

#Relevant Columns
data = data[['CONTENT', 'CLASS']]
print("\nRelevant Columns:\n",data.to_string(max_colwidth=40, justify='left', max_rows=10))
print("\nDimensions of Relevant Columns:\n",data.shape)

#Distribution of Classes
print("\nClass Distribution:\n",data['CLASS'].value_counts())

#Percentage of each Class
print("\nClass Distribution in %:\n",data['CLASS'].value_counts(normalize=True)*100)

###############################################
#Requirements 3-7: Data Preprocessing and Preparation

vectorization, tfidf, train_tfidf, test_tfidf, y_train, y_test = prepare_data(data)

###############################################
#Requirements 8-11: Model Training and Testing

classify_data(vectorization, tfidf, train_tfidf, test_tfidf, y_train, y_test)