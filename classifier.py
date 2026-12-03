from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix


def classify_data(vectorization, tfidf, train_tfidf, test_tfidf, y_train, y_test):

    ###############################################
    #8) Naive Bayes Classifier

    #Create and train a Multinomial Naive Bayes classifier
    classifier = MultinomialNB().fit(train_tfidf, y_train)

    ###############################################
    #9) Five-Fold Cross-Validation

    #Set the number of folds
    folds = 5

    #Cross validate the classifier on the training data
    accuracy_values = cross_val_score(classifier, train_tfidf, y_train, scoring='accuracy', cv=folds)

    #Display the accuracy of each fold
    print("\nAccuracy of Each Fold:\n",accuracy_values*100)

    #Display the mean accuracy
    print("\nMean Accuracy:",round(100*accuracy_values.mean(),2),"%")

    ###############################################
    #10) Model Testing

    #Predict the classes of the testing data
    y_test_pred = classifier.predict(test_tfidf)

    #Create and display the confusion matrix
    print("\nConfusion Matrix:\n",confusion_matrix(y_test, y_test_pred))

    #Calculate the accuracy of the classifier
    accuracy = 100.0 * (y_test == y_test_pred).sum() / test_tfidf.shape[0]

    #Display the accuracy of the classifier
    print("\nAccuracy of the Classifier:",round(accuracy,2),"%")

    ###############################################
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