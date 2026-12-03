import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer


def prepare_data(data):

    ###############################################
    #3) Data Preprocessing

    #Download English Stop Words
    nltk.download('stopwords')

    #Extract English Stop Words
    stop_wrds = stopwords.words('english')

    #Create an object that extracts words, removes stop words and counts occurrences
    vectorization = CountVectorizer(stop_words = stop_wrds)

    #Extract vocabulary and count word occurrences after removing stop words
    document_term_matrix = vectorization.fit_transform(data['CONTENT'])

    ###############################################
    #4) Highlights of Output

    #Data Shape
    print("\nDimensions of Transformed Data, Excluding Stop Words:\n",document_term_matrix.shape)

    #Extract the Vocabulary
    vocabulary = vectorization.get_feature_names_out()

    #Display sample vocabulary words
    print("\nSample Words:\n",vocabulary[800:830])

    ###############################################
    #5) Downscale using TF-IDF

    #Creating the TF-IDF transformer
    tfidf = TfidfTransformer()

    #Converting numerical word counts into TF-IDF weights
    tfidf_matrix = tfidf.fit_transform(document_term_matrix)

    #Dimensions of Transformed Data
    print("\nDimensions of TF-IDF Data:\n",tfidf_matrix.shape)

    #Display Sample of TF-IDF Weights of the first comment
    print("\nTF-IDF Data Weights:\n",tfidf_matrix[0].data)

    ###############################################
    #6) Shuffling the Dataset

    #Randomly shuffle all rows in the dataset
    dataset = data.sample(frac=1, random_state=3)

    #Display first 5 rows
    print("\nFirst 5 Rows of Shuffled Data:\n",dataset.head().to_string(max_colwidth=40, justify='left'))

    #Dimensions of Shuffled Data
    print("\nDimensions of Shuffled Data:\n",dataset.shape)

    ###############################################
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

    #Return the prepared features, labels and fitted transformers
    return vectorization, tfidf, train_tfidf, test_tfidf, y_train, y_test