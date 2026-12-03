import pandas as pd
import os
import nltk
from nltk.corpus import stopwords
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix

#1) Load the data into a pandas data fram
path = os.path.dirname(os.path.abspath(__file__))
filename = "Youtube02-KatyPerry.csv"
fullpath = os.path.join(path, filename)
folder= fullpath

data = pd.read_csv(folder)

#2) Data Exploration and Presentation
#Column Names
print("\nColumn Names:\n",data.columns)
#First 5 Rows
print("\nFirst Five Rows:\n", data.head().to_string(max_colwidth=40, justify='left'))
#Data Shape
print("\nDimensions of Data:\n",data.shape)
#Relevant Columns
data = data[['CONTENT', 'CLASS']]
print("\nRelevant Columns:\n", data.to_string(max_colwidth=40, justify='left', max_rows=10))
print("\nDimensions of Relevant Columns:\n",data.shape)
#Distribution of Classes
print("\nClass Distribution:\n",data['CLASS'].value_counts())
#Percentage of each Class
print("\nClass Distribution in %:\n",data['CLASS'].value_counts(normalize=True)*100)

#3) Data Preprocessing
#Download English Stop Words
nltk.download('stopwords')
#Extract English Stop Words
stop_wrds = stopwords.words('english')
#Creates a object that can extract words, removes stop words and count occurrences
vectorization = CountVectorizer(stop_words = stop_wrds)
#Extract vocabulary and count word occurrences after removing stop words
document_term_matrix = vectorization.fit_transform(data['CONTENT'])

#4) Highlights of Output
#Data Shape
print("\nDimensions of Transformed Data, Excluding Stop Words:\n",document_term_matrix.shape)
#Extract the Vocabulary
vocabulary = vectorization.get_feature_names_out()
#Displaying sample words. 800 to 830 is the index
print("\nSample Words:\n",vocabulary[800:830])

#5) Downscale using TF-IDF
#Creating the TF-IDF transformer
tfidf = TfidfTransformer()
#Converting numerical word counts into TF-TDF weights
tfidf_matrix = tfidf.fit_transform(document_term_matrix)
print("\nDimensions of TF-IDF Data:\n",tfidf_matrix.shape)
#Dimensions of Transformed Data
#Display Sample of TF-IDF Weights of the first comment
print("\nTF-IDF Data Weights:\n",tfidf_matrix[0].data)

#6)Shuffling the Dataset
#Randomly shuffle of all the rows in the dataset
dataset = data.sample(frac=1, random_state=3)
#Display first 5 rows
print("\nFirst 5 Rows of Shuffled Data:\n",dataset.head().to_string(max_colwidth=40, justify='left'))
#Dimensions of Shuffeled Data
print("\nDimensions of Shuffled Data:\n",dataset.shape)

#7) Splitting the Dataset
train_size = int(len(dataset)*0.75)
#Split the dataset into 75% training and 25% testing using pandas
training_data = dataset.iloc[:train_size]
testing_data = dataset.iloc[train_size:]
#Separating the features from the class labels
X_train = training_data['CONTENT']
y_train = training_data['CLASS']
X_test = testing_data['CONTENT']
y_test = testing_data['CLASS']
#Display the dimensions of the training and testing data
print("\nDimensions of Training Data:\n",training_data.shape)
print("\nDimensions of Testing Data:\n",testing_data.shape)
#Display the distribution of training and testing classes
print("\nTraining Class Distribution:\n",y_train.value_counts())
print("\nTesting Class Distribution:\n",y_test.value_counts())
#Convert training comments into numerical word counts
train_tc = vectorization.fit_transform(X_train)
#Convert testing comments using the training vocabulary
test_tc = vectorization.transform(X_test)
#Apply TF-IDF to the training data
train_tfidf = tfidf.fit_transform(train_tc)
#Apply the learned TF-IDF transformation to the testing data
test_tfidf = tfidf.transform(test_tc)
#Display dimensions of the final training and testing features
print("\nDimensions of Training Features:\n",train_tfidf.shape)
print("\nDimensions of Testing Features:\n",test_tfidf.shape)

#8) Naive Bayes Classifier 
#Create and train a Multinomial Naive Bayes classifier
classifier = MultinomialNB().fit(train_tfidf, y_train)

#9) Five-Fold Cross-Validation
#Set the number of folds
folds = 5
#Cross validate the classifier on the training data
accuracy = cross_val_score(classifier, train_tfidf, y_train, scoring='accuracy', cv=folds)
#Display the accuracy of each fold
print("\nAccuracy of Each Fold:\n",accuracy*100)
#Display the mean accuracy
print("\nMean Accuracy:",round(100*accuracy.mean(),2),"%")

#10) Model Testing
#Predict the classes of the testing data
y_test_pred = classifier.predict(test_tfidf)
#Create and display the confusion matrix
print("\nConfusion Matrix:\n",confusion_matrix(y_test, y_test_pred))
#Calculate the accuracy of the classifier
accuracy = 100.0 * (y_test == y_test_pred).sum() / test_tfidf.shape[0]
#Display the accuracy of the classifier
print("\nAccuracy of the Classifier:",round(accuracy,2),"%")

#11) Predicting New Comments
#Define new comments
input_data = [
    'I love this song, shes the best!',
    'Please subscribe and donate to my channel and check out my videos',
    'This is my song I have been waiting for',
    'Visit my website to earn free money now',
    'Katy Perry has a voice that can change hearts',
    'The concert is going to be amazing'
]

#Transform input data using CountVectorizer
input_tc = vectorization.transform(input_data)

#Transform vectorized data using TF-IDF
input_tfidf = tfidf.transform(input_tc)

#Predict the output categories
predictions = classifier.predict(input_tfidf)

#Define the category map
category_map = {0: 'Ham', 1: 'Spam'}

#Display the predicted categories
for sent, category in zip(input_data, predictions):
    print("\nInput:",sent,"\nPredicted Category:",category_map[category])