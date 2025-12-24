import pandas as pd
import numpy as np
import itertools
import seaborn as sns
import nltk, re, string
from string import punctuation
from nltk.corpus import stopwords
import matplotlib.pyplot as plt 
# %matplotlib inline
from sklearn.metrics import  accuracy_score, f1_score, precision_score,confusion_matrix, recall_score, roc_auc_score

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split,cross_val_score
#machine learning
from sklearn.linear_model import PassiveAggressiveClassifier,LogisticRegression
# machine learning
from sklearn.naive_bayes import MultinomialNB,GaussianNB


nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')



df = pd.read_csv('train.csv')
df2 = pd.read_csv('test.csv')

df.head()
df2.head()



df.info()
df2.info()




# percentage counts of each class
counts = df['target'].value_counts()
percentages = df['target'].value_counts(normalize=True) * 100

print("Class Counts:\n", counts)
print("\nClass Percentages:\n", percentages.round(2))

# bar chart
target_counts = df['target'].value_counts()
plt.figure(figsize=(7, 4))
target_counts.plot(kind='bar', color=['skyblue', 'salmon'])
plt.title('Count of Entries by Target')
plt.xlabel('Target')
plt.ylabel('Count')
plt.xticks([0, 1], ['Not Disaster', 'Disaster'], rotation=0)

plt.show()

df['keyword_present'] = df['keyword'].apply(lambda x: 'Present' if pd.notnull(x) else 'Missing')

grouped_counts = df.groupby(['target', 'keyword_present']).size().unstack()

grouped_counts.plot(kind='bar', figsize=(6, 4), color=['salmon', 'skyblue'])
plt.title('Keyword Presence by Target')
plt.xlabel('Target')
plt.ylabel('Count')
plt.xticks([0, 1], ['Not Disaster', 'Disaster'], rotation=0)
plt.legend(title='Keyword', loc='upper right')

plt.show()



from collections import Counter
df_filtered = df[df['keyword'].notnull()]

keywords_target_0 = df[df['target'] == 0]['keyword']
keywords_target_1 = df[df['target'] == 1]['keyword']

top_20_keywords_0 = Counter(keywords_target_0).most_common(20)
top_20_keywords_1 = Counter(keywords_target_1).most_common(20)

df_top_20_0 = pd.DataFrame(top_20_keywords_0, columns=['Keyword', 'Count'])
df_top_20_1 = pd.DataFrame(top_20_keywords_1, columns=['Keyword', 'Count'])

plt.figure(figsize=(8, 6))
sns.barplot(x='Count', y='Keyword', data=df_top_20_0, palette="Blues_d")
plt.title('Top 20 Keywords for Not Disaster Tweets')
plt.show()

plt.figure(figsize=(8, 6))
sns.barplot(x='Count', y='Keyword', data=df_top_20_1, palette="Reds_d")
plt.title('Top 20 Keywords for Disaster Tweets')
plt.show()




df['location_present'] = df['location'].apply(lambda x: 'Present' if pd.notnull(x) else 'Missing')

grouped_counts = df.groupby(['target', 'location_present']).size().unstack()

grouped_counts.plot(kind='bar', figsize=(6, 4), color=['salmon', 'skyblue'])
plt.title('Location Presence by Target')
plt.xlabel('Target')
plt.ylabel('Count')
plt.xticks([0, 1], ['Disaster', 'Not Disaster'], rotation=0)
plt.legend(title='Location', loc='upper right')

plt.show()



df_filtered = df[df['location'].notnull()]

locations_target_0 = df_filtered[df['target'] == 0]['location']
locations_target_1 = df_filtered[df['target'] == 1]['location']

top_20_locations_0 = Counter(locations_target_0).most_common(20)
top_20_locations_1 = Counter(locations_target_1).most_common(20)

df_top_20_0 = pd.DataFrame(top_20_locations_0, columns=['Location', 'Count'])
df_top_20_1 = pd.DataFrame(top_20_locations_1, columns=['Location', 'Count'])

plt.figure(figsize=(8, 6))
sns.barplot(x='Count', y='Location', data=df_top_20_0, palette="Blues_d")
plt.title('Top 20 Locations for Not Disaster Tweets')
plt.show()

plt.figure(figsize=(8, 6))
sns.barplot(x='Count', y='Location', data=df_top_20_1, palette="Reds_d")
plt.title('Top 20 Locations for Disaster Tweets')
plt.show()



# Step 1: Function to extract hashtags (case-sensitive)
def extract_hashtags(text):
    return re.findall(r'#\w+', str(text))  # str(text) handles any non-string values

# Step 2: Apply extraction on 'text' column
df['hashtags'] = df['text'].apply(extract_hashtags)

# Step 3: Separate hashtags by class (target = 0 and 1)
hashtags_target_0 = [
    hashtag
    for hashtags, target in zip(df['hashtags'], df['target'])
    if target == 0
    for hashtag in hashtags
]

hashtags_target_1 = [
    hashtag
    for hashtags, target in zip(df['hashtags'], df['target'])
    if target == 1
    for hashtag in hashtags
]

# Step 4: Get top 50 hashtags for both classes
top_50_hashtags_0 = Counter(hashtags_target_0).most_common(50)
top_50_hashtags_1 = Counter(hashtags_target_1).most_common(50)

# Step 5: Convert to DataFrames for plotting
df_top_50_0 = pd.DataFrame(top_50_hashtags_0, columns=['Hashtag', 'Count'])
df_top_50_1 = pd.DataFrame(top_50_hashtags_1, columns=['Hashtag', 'Count'])

# Step 6: Plot for non-disaster tweets
plt.figure(figsize=(8, 11))
sns.barplot(x='Count', y='Hashtag', data=df_top_50_0, palette="Blues_d")
plt.xticks(np.arange(0, df_top_50_0['Count'].max() + 1, step=1))
plt.title('Top 50 Hashtags for Not Disaster Tweets')
plt.xlabel('Count')
plt.ylabel('Hashtag')
plt.tight_layout()
plt.show()

# Step 7: Plot for disaster tweets
plt.figure(figsize=(8, 11))
sns.barplot(x='Count', y='Hashtag', data=df_top_50_1, palette="Reds_d")
plt.xticks(np.arange(0, df_top_50_1['Count'].max() + 1, step=5))
plt.title('Top 50 Hashtags for Disaster Tweets')
plt.xlabel('Count')
plt.ylabel('Hashtag')
plt.tight_layout()
plt.show()

#  finding duplicate entries
duplicate_text = df[df["text"].duplicated(keep=False)]
unique_targets = duplicate_text.groupby('text').filter(lambda x: x["target"].nunique() != 1)
indices = unique_targets.index.tolist()

for index in indices:
    print(df.loc[index])



stop = set(stopwords.words('english'))
punctuation = list(string.punctuation)
stop.update(punctuation)

# Removing stop words which are unneccesary from headline news
def remove_stopwords(text):
    final_text = []
    for i in text.split():
        if i.strip().lower() not in stop:
            final_text.append(i.strip())
    return " ".join(final_text)

# print(df2.columns)



df_1 = df[df['target']==1]
df_0 = df[df['target']==0]
df_1['text']=df_1['text'].apply(remove_stopwords)
df_0['text']=df_0['text'].apply(remove_stopwords)
df2['text'] = df2['text'].apply(remove_stopwords)


from wordcloud import WordCloud
plt.figure(figsize = (20,20)) # Text that is Disaster tweets
wc = WordCloud(max_words = 1000 , width = 1600 , height = 800).generate(" ".join(df_1.text))
plt.imshow(wc , interpolation = 'bilinear')



plt.figure(figsize = (20,20)) # Text that is Normal Tweets
wc = WordCloud(max_words = 1000 , width = 1600 , height = 800).generate(" ".join(df_0.text))
plt.imshow(wc , interpolation = 'bilinear')



import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
lemma = WordNetLemmatizer()

# #creating list of possible stopwords from nltk library
stop = stopwords.words('english')

def cleanTweet(txt):
  # lowercaing
    txt = txt.lower()
    # tokenization
    # words = nltk.word_tokenize(txt)
    words = word_tokenize(txt)

  # removing stopwords & mennatizing the words
    words = ' '.join([lemma.lemmatize(word) for word in words if word not in (stop)])
    text = "".join(words)
  # removing non-alphabetic characters
    txt = re.sub('[^a-z]',' ',text)
    return txt  

df['cleaned_tweets'] = df['text'].apply(cleanTweet)
df2['cleaned_tweets'] = df2['text'].apply(cleanTweet)
df.head()



y = df.target
X=df.cleaned_tweets
X_1=df2.cleaned_tweets


X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.20,stratify=y, random_state=0)


tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.8, ngram_range=(1,2))
tfidf_train_2 = tfidf_vectorizer.fit_transform(X_train)
tfidf_test_2 = tfidf_vectorizer.transform(X_test)
tfidf2_test_2 = tfidf_vectorizer.transform(X_1)


## Model Fitting
mnb_tf = MultinomialNB()
mnb_tf.fit(tfidf_train_2, y_train)



from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt

k_values = list(range(2, 21))
mean_accuracies = []

for k in k_values:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(mnb_tf, tfidf_train_2, y_train, cv=skf, scoring='accuracy')
    mean_accuracies.append(scores.mean())

plt.plot(k_values, mean_accuracies, marker='o')
plt.xlabel('k (number of folds)')
plt.ylabel('Mean Accuracy')
plt.title('Cross-Validation Accuracy vs. k')
plt.grid(True)
plt.show()

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scores = cross_val_score(mnb_tf, tfidf_train_2, y_train, cv=skf, scoring='accuracy')
scores.mean()
# kfold = model_selection.KFold(n_splits=10)
# scoring = 'accuracy'

# acc_mnb2 = cross_val_score(estimator = mnb_tf, X = tfidf_train_2, y = y_train, cv = kfold,scoring=scoring)
# acc_mnb2.mean()



#  training data predictions
pred_mnb2 = mnb_tf.predict(tfidf_test_2)

# Make predictions on the test set
y_test_pred = mnb_tf.predict(tfidf2_test_2)

submission_df1 = pd.DataFrame({
    'id': df2['id'],
    'bigram multinomial target': mnb_tf.predict(tfidf2_test_2)
})

CM=confusion_matrix(y_test,pred_mnb2)
sns.heatmap(CM,cmap= "Blues", linecolor = 'black' , linewidth = 1 , annot = True, fmt='' , xticklabels = ['Normal', 'Disaster'] , yticklabels = ['Normal', 'Disaster'])

TN = CM[0][0]
FN = CM[1][0]
TP = CM[1][1]
FP = CM[0][1]
specificity = TN/(TN+FP)

acc= accuracy_score(y_test, pred_mnb2)

prec = precision_score(y_test, pred_mnb2)
rec = recall_score(y_test, pred_mnb2)
f1 = f1_score(y_test, pred_mnb2)


model_results =pd.DataFrame([['Multinomial Naive Bayes - TFIDF-Bigram',acc, prec,rec,specificity, f1]],
               columns = ['Model', 'Accuracy','Precision', 'Sensitivity','Specificity', 'F1 Score'])

model_results



pass_tf = PassiveAggressiveClassifier()
pass_tf.fit(tfidf_train_2, y_train)


from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt

k_values = list(range(2, 21))  # Trying k from 2 to 20
mean_accuracies = []

for k in k_values:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(pass_tf, tfidf_train_2, y_train, cv=skf, scoring='accuracy')
    mean_accuracies.append(scores.mean())

# Plotting
plt.plot(k_values, mean_accuracies, marker='o')
plt.xlabel('k (number of folds)')
plt.ylabel('Mean Accuracy')
plt.title('Cross-Validation Accuracy vs. k for pass_tf')
plt.grid(True)
plt.show()

skf = StratifiedKFold(n_splits=18, shuffle=True, random_state=42)
scores = cross_val_score(pass_tf, tfidf_train_2, y_train, cv=skf, scoring='accuracy')
scores.mean()


pred_pass2 = pass_tf.predict(tfidf_test_2)
submission_df3 = pd.DataFrame({
    'id': df2['id'],
    'bigram passive-agressive target': pass_tf.predict(tfidf2_test_2)
})
CM=confusion_matrix(y_test,pred_pass2)
sns.heatmap(CM,cmap= "Blues", linecolor = 'black' , linewidth = 1 , annot = True, fmt='' , xticklabels = ['Normal', 'Disaster'] , yticklabels = ['Normal', 'Disaster'])

acc = accuracy_score(y_test, pred_pass2)
prec = precision_score(y_test, pred_pass2)
rec = recall_score(y_test, pred_pass2)
f1 = f1_score(y_test, pred_pass2)

results =pd.DataFrame([['Passive Aggressive Classifier - TFIDF-Bigram',acc, prec,rec,specificity, f1]],
               columns = ['Model', 'Accuracy','Precision', 'Sensitivity','Specificity', 'F1 Score'])
# results = model_results.append(results, ignore_index = True)
results = pd.concat([model_results, results], ignore_index=True)

results


tfidf_vectorizer_3 = TfidfVectorizer(stop_words='english', max_df=0.8, ngram_range=(1,3))
tfidf_train_3 = tfidf_vectorizer_3.fit_transform(X_train)
tfidf_test_3 = tfidf_vectorizer_3.transform(X_test)
tfidf3_test_2 = tfidf_vectorizer_3.transform(X_1)


mnb_tf3 = MultinomialNB()
mnb_tf3.fit(tfidf_train_3, y_train)


from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt

k_values = list(range(2, 21))  # Try k from 2 to 20
mean_accuracies = []

for k in k_values:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(mnb_tf, tfidf_train_3, y_train, cv=skf, scoring='accuracy')
    mean_accuracies.append(scores.mean())

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(k_values, mean_accuracies, marker='o', color='blue')
plt.xlabel('k (Number of Folds)')
plt.ylabel('Mean Accuracy')
plt.title('Cross-Validation Accuracy vs. k (on tfidf_train_3)')
plt.grid(True)
plt.show()

skf = StratifiedKFold(n_splits=15, shuffle=True, random_state=42)
scores = cross_val_score(mnb_tf, tfidf_train_3, y_train, cv=skf, scoring='accuracy')
scores.mean()


pred_mnb3 = mnb_tf3.predict(tfidf_test_3)
# Second model
submission_df2 = pd.DataFrame({
    'id': df2['id'],
    'trigram passive-agressive target': mnb_tf3.predict(tfidf3_test_2)
})
CM=confusion_matrix(y_test,pred_mnb3)
sns.heatmap(CM,cmap= "Blues", linecolor = 'black' , linewidth = 1 , annot = True, fmt='' , xticklabels = ['Normal', 'Disaster'] , yticklabels = ['Normal', 'Disaster'])

acc = accuracy_score(y_test, pred_mnb3)
prec = precision_score(y_test, pred_mnb3)
rec = recall_score(y_test, pred_mnb3)
f1 = f1_score(y_test, pred_mnb3)

mod_results =pd.DataFrame([['Multinomial Naive Bayes - TFIDF-Trigram',acc, prec,rec,specificity, f1]],
               columns = ['Model', 'Accuracy','Precision', 'Sensitivity','Specificity', 'F1 Score'])
results = pd.concat([model_results, results], ignore_index=True)

# results = results.append(mod_results, ignore_index = True)
results



from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt
from sklearn.linear_model import PassiveAggressiveClassifier

# Initialize the classifier
pass_tf3 = PassiveAggressiveClassifier()

k_values = list(range(2, 21))  # Try k from 2 to 20
mean_accuracies = []

for k in k_values:
    # Stratified KFold with different values of k
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(pass_tf3, tfidf_train_3, y_train, cv=skf, scoring='accuracy')
    mean_accuracies.append(scores.mean())

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(k_values, mean_accuracies, marker='o', color='blue')
plt.xlabel('k (Number of Folds)')
plt.ylabel('Mean Accuracy')
plt.title('Cross-Validation Accuracy vs. k (on tfidf_train_3)')
plt.grid(True)
plt.show()

pass_tf3 = PassiveAggressiveClassifier()
pass_tf3.fit(tfidf_train_3, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scores = cross_val_score(pass_tf3, tfidf_train_3, y_train, cv=skf, scoring='accuracy')
# ## cross validation
# kfold = model_selection.KFold(n_splits=10)
# scoring = 'accuracy'

# acc_pass3 = cross_val_score(estimator = pass_tf3, X = tfidf_train_3, y = y_train, cv = kfold,scoring=scoring)
scores.mean()



pred_pass3 = pass_tf3.predict(tfidf_test_3)
submission_df4 = pd.DataFrame({
    'id': df2['id'],
    'trigram passive_agressive target': pass_tf3.predict(tfidf3_test_2)
})
CM=confusion_matrix(y_test,pred_pass3)
sns.heatmap(CM,cmap= "Blues", linecolor = 'black' , linewidth = 1 , annot = True, fmt='' , xticklabels = ['Normal', 'Disaster'] , yticklabels = ['Normal', 'Disaster'])

acc = accuracy_score(y_test, pred_pass3)
prec = precision_score(y_test, pred_pass3)
rec = recall_score(y_test, pred_pass3)
f1 = f1_score(y_test, pred_pass3)

mod1_results =pd.DataFrame([['Passive Aggressive Classifier - TFIDF-Trigram',acc, prec,rec,specificity, f1]],
               columns = ['Model', 'Accuracy','Precision', 'Sensitivity','Specificity', 'F1 Score'])
# results = results.append(mod1_results, ignore_index = True)
results = pd.concat([model_results, results], ignore_index=True)

results



def most_informative_feature_for_binary_classification(vectorizer, classifier, n=100):
    """
    See: https://stackoverflow.com/a/26980472
    
    Identify most important features if given a vectorizer and binary classifier. Set n to the number
    of weighted features you would like to show. (Note: current implementation merely prints and does not 
    return top classes.)
    """

    class_labels = classifier.classes_
    feature_names = vectorizer.get_feature_names_out()
    topn_class1 = sorted(zip(classifier.coef_[0], feature_names))[:n]
    topn_class2 = sorted(zip(classifier.coef_[0], feature_names))[-n:]

    for coef, feat in topn_class1:
        print(class_labels[0], coef, feat)

    print()

    for coef, feat in reversed(topn_class2):
        print(class_labels[1], coef, feat)



most_informative_feature_for_binary_classification(tfidf_vectorizer_3, pass_tf3, n=10)
most_informative_feature_for_binary_classification(tfidf_vectorizer, mnb_tf, n=10)



sentences = [
  "Just happened a terrible car crash",
    "Heard about #earthquake is different cities, stay safe everyone.",
    "No I don't like cold!",
    "@RosieGray Now in all sincerety do you think the UN would move to Israel if there was a fraction of a chance of being annihilated?"
  ]

tfidf_trigram = tfidf_vectorizer_3.transform(sentences)


predictions = pass_tf3.predict(tfidf_trigram)

for text, label in zip(sentences, predictions):
    if label==1:
        target="Disaster Tweet"
        print("text:", text, "\nClass:", target)
        print()
    else:
        target="Normal Tweet"
        print("text:", text, "\nClass:", target)
        print()



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# TF-IDF with bigrams
# vectorizer = TfidfVectorizer(ngram_range=(2, 3), max_features=3000)
# vectorizer = TfidfVectorizer(ngram_range=(2, 3), max_features=3000)
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.8, ngram_range=(2,3))
X_tfidf = tfidf_vectorizer.fit_transform(df.cleaned_tweets)
y = df['target']

# PCA requires dense input
X_dense = X_tfidf.toarray()

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_dense)

# PCA
# pca = PCA(n_components=100)
pca = PCA(n_components=0.95)  # Retain 95% of the variance
X_pca = pca.fit_transform(X_scaled)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

# Model
pac = PassiveAggressiveClassifier()
pac.fit(X_train, y_train)
y_pred = pac.predict(X_test)

# Evaluation
print("PAC Accuracy with PCA:", accuracy_score(y_test, y_pred))
print("PCA explained variance ratio sum:", pca.explained_variance_ratio_.sum())



from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

y = df.target
X=df.cleaned_tweets
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.20,stratify=y, random_state=0)

# Define the pipeline
nb_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
    ('clf', MultinomialNB())
])

# Define the parameter grid
nb_grid = {
    'tfidf__ngram_range': [(1, 2), (1, 3)],  # bigram and trigram
    'tfidf__max_df': [0.8, 0.9, 1.0],
    'tfidf__min_df': [1, 2],
    'clf__alpha': [0.01, 0.1, 1.0]
}


# Grid Search
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
nb_search = GridSearchCV(nb_pipeline, nb_grid, cv=cv, n_jobs=-1, verbose=1)
nb_search.fit(X_train, y_train)

# Best parameters
print("Best Params (MultinomialNB):", nb_search.best_params_)

# Prediction and evaluation on training data
y_pred_nb = nb_search.predict(X_test)

# prediction on test data
y2_pred = nb_search.predict(X_1)

# Create submission DataFrame
submission_df5 = pd.DataFrame({
    'id': df2['id'],
    'fine tuned multinomial target': y2_pred
})


# Metrics
acc = accuracy_score(y_test, y_pred_nb)
prec = precision_score(y_test, y_pred_nb)
rec = recall_score(y_test, y_pred_nb)
f1 = f1_score(y_test, y_pred_nb)

# Results in DataFrame
model_results = pd.DataFrame([['Multinomial Naive Bayes (Tuned - Bigram/Trigram)', acc, prec, rec, specificity, f1]],
               columns=['Model', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score'])

model_results

from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

# PAC pipeline with TF-IDF
pac_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
    ('clf', PassiveAggressiveClassifier(random_state=42))
])

# Hyperparameter grid
pac_params = {
    'clf__C': [0.01, 0.1, 1.0, 10.0],
    'clf__max_iter': [500, 1000],
    'tfidf__ngram_range': [(1,2), (1,3)],
    'tfidf__max_df': [0.8, 0.9, 1.0],
    'tfidf__min_df': [1, 2]
}

# GridSearchCV
pac_grid = GridSearchCV(pac_pipeline, pac_params, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
pac_grid.fit(X_train, y_train)

# Best parameters
print("Best params for PAC:", pac_grid.best_params_)

# Predict and evaluate
y_pred_pac = pac_grid.predict(X_test)

# prediction on test data
y2_pred = pac_grid.predict(X_1)

# Create submission DataFrame
submission_df6 = pd.DataFrame({
    'id': df2['id'],
    'fine tuned passive_agressive target': y2_pred
})

# Metrics
acc = accuracy_score(y_test, y_pred_pac)
prec = precision_score(y_test, y_pred_pac)
rec = recall_score(y_test, y_pred_pac)
f1 = f1_score(y_test, y_pred_pac)

# Append results
pac_result = pd.DataFrame([['Passive Aggressive Classifier (Tuned)', acc, prec, rec, specificity, f1]],
               columns=['Model', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score'])

results = pd.concat([model_results, pac_result], ignore_index=True)

# Display all model results
results


final_submission = pd.concat([submission_df1, submission_df2, submission_df3, submission_df4,submission_df5,submission_df6], ignore_index=True)

# Save to CSV
final_submission.to_csv('submission.csv', index=False)
print("Submission file created with all model predictions as rows.")



# =====================================BERT========================================

import string
import re
import nltk
nltk.download('stopwords')
from collections import Counter

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
import keras_core as keras
import keras_nlp
from transformers import BertTokenizer, BertForSequenceClassification

from nltk.corpus import stopwords
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

stop = set(stopwords.words('english'))

# ====================HANDLING DUPLICATES==================
# Find all texts that appear more than once
duplicate_text = df[df["text"].duplicated(keep=False)]
print("🔁 Total duplicate rows (same text):", len(duplicate_text))

# Show all duplicated rows
print("🧾 All duplicate rows:")
print(duplicate_text.sort_values("text"))

# Find conflicting duplicates
confusing_duplicates = duplicate_text.groupby("text").filter(lambda x: x["target"].nunique() != 1)
print("⚠️ Confusing duplicates (same text, different target):", len(confusing_duplicates))

# Show them
print(confusing_duplicates.sort_values("text"))

# Find non-confusing duplicates
non_confusing_duplicates = duplicate_text.groupby("text").filter(lambda x: x["target"].nunique() == 1)
print("✅ Non-confusing duplicates (same text, same target):", len(non_confusing_duplicates))

# Show them
print(non_confusing_duplicates.sort_values("text"))

# Get the row indices to remove
indices_to_remove = confusing_duplicates.index.tolist()

# Remove them from the original dataframe
df_cleaned = df.drop(indices_to_remove).reset_index(drop=True)

print("🧹 Removed rows:", len(indices_to_remove))
print("📊 Original dataset size:", len(df))
print("📉 Cleaned dataset size:", len(df_cleaned))

# Show first 10 rows of the cleaned dataset
df_cleaned.head(10)

# ===============================MODELING=====================
# ///////////////GIVE ME ALL CODE IN DETAIL ////df = pd.read\_csv('train.csv')
df2 = pd.read\_csv('test.csv')import tensorflow as tf
from transformers import DistilBertTokenizer, TFDistilBertForSequenceClassification
from sklearn.model\_selection import train\_test\_split
from sklearn.metrics import confusion\_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

# Hyperparameters

BATCH\_SIZE = 32
EPOCHS = 5

# Prepare data

X = train\_data\["cleaned\_text"]
y = train\_data\["target"]
X\_train, X\_val, y\_train, y\_val = train\_test\_split(X, y, test\_size=0.2, random\_state=42)
X\_test = test\_data\["cleaned\_text"]

# Load DistilBERT tokenizer

tokenizer = DistilBertTokenizer.from\_pretrained('distilbert-base-uncased')

# Tokenize the data

def tokenize\_data(texts):
return tokenizer(texts.tolist(), padding=True, truncation=True, max\_length=160, return\_tensors='tf')

X\_train\_tokenized = tokenize\_data(X\_train)
X\_val\_tokenized = tokenize\_data(X\_val)

# Load DistilBERT model for classification

model = TFDistilBertForSequenceClassification.from\_pretrained('distilbert-base-uncased', num\_labels=2)

# Compile the model

model.compile(
loss=tf.keras.losses.SparseCategoricalCrossentropy(from\_logits=True),
optimizer=tf.keras.optimizers.Adam(1e-5),
metrics=\["accuracy"]
)

# Train the model

history = model.fit(
X\_train\_tokenized\['input\_ids'],  # Tokenized inputs
y\_train,
batch\_size=BATCH\_SIZE,
epochs=EPOCHS,
validation\_data=(X\_val\_tokenized\['input\_ids'], y\_val)
)

# Predict on training data

y\_train\_pred = model.predict(X\_train\_tokenized\['input\_ids'])

# Plot confusion matrix for training data

display = ConfusionMatrixDisplay.from\_predictions(
y\_train,
np.argmax(y\_train\_pred.logits, axis=1),
display\_labels=\["Not Disaster", "Disaster"],
cmap=plt.cm.Blues
)
display.ax\_.set\_title("Confusion Matrix: Training Dataset")
plt.show()

# Calculate F1 Score for training data

tn, fp, fn, tp = confusion\_matrix(y\_train, np.argmax(y\_train\_pred.logits, axis=1)).ravel()
f1\_score\_train = tp / (tp + (fp + fn) / 2)
print("Training F1 score:", f1\_score\_train)

# Predict on validation data

y\_val\_pred = model.predict(X\_val\_tokenized\['input\_ids'])

# Plot confusion matrix for validation data

display = ConfusionMatrixDisplay.from\_predictions(
y\_val,
np.argmax(y\_val\_pred.logits, axis=1),
display\_labels=\["Not Disaster", "Disaster"],
cmap=plt.cm.Blues
)
display.ax\_.set\_title("Confusion Matrix: Validation Dataset")
plt.show()

# Calculate F1 Score for validation data

tn, fp, fn, tp = confusion\_matrix(y\_val, np.argmax(y\_val\_pred.logits, axis=1)).ravel()
f1\_score\_val = tp / (tp + (fp + fn) / 2)
print("Validation F1 score:", f1\_score\_val)///////////////NOW I WOULD LIKE TO IMPLEMENT THIS MODEL ACCORDING TO MY DATASET. BUT I DO NOT KNOW WHICH AND HOW AND WHY DATA TO USE DURING TRAINING AND WHICH, HOW AND WHY TO DURING TESTING. I WANT TO KNOW ALL EVALUATION METRICS LIKE Model', 'Accuracy','Precision', 'Sensitivity','Specificity', 'F1 Score. HOW CAN I FIGURE OUT IF MY MODEL IS DOING WHAT IN THIS PARTICULAR STEP GIVE ME NECASSARY PRINTS SO THAT I CAN UNDERSTAND . TELL ME THE ROLE OF K-FOLD AND IMPLEMENT THAT TOO WITH SPECIFYING REASON OF USING IT AND TELL ME HOW MANY K-FOLDS ARE BEING USED IN MY CASE AND HOW MY DATA IS SPLITTING . ///////////MAKE GRAPH LIKE THIS TOOfor k in k\_values:
skf = StratifiedKFold(n\_splits=k, shuffle=True, random\_state=42)
scores = cross\_val\_score(mnb\_tf, tfidf\_train\_2, y\_train, cv=skf, scoring='accuracy')
mean\_accuracies.append(scores.mean())

plt.plot(k\_values, mean\_accuracies, marker='o')
plt.xlabel('k (number of folds)')/////////////
plt.ylabel('Mean Accuracy')
plt.title('Cross-Validation Accuracy vs. k')
plt.grid(True)
plt.show() ///////
