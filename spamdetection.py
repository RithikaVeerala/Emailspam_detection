new_email=["invoice"]
new_email_vectorized=vectorizer.transform(new_email)
prediction=model.predict(new_email_vectorized)
if prediction==1:
  print("the email is classified as spam")    
else:
  print("the email is classified as not spam")
  data={
    'message':[
'you own lottery',
'extra income',
'won cash prize',
'limited time offer',
'get rich quick',
'buy 1 get 1 free',
'but lamborgini with 1 rupee',
'you won 1 crore coupon',
'get loan of 100 crore today',
'congratulations you won lattery',
'do not miss this',
'join this zoom meeting at 10am',
'reminder',
'upgrade your plan',
'your otp is',
'update your payment method',
'bank statement',
'verify its you',
'invoice',
'payment confirmed'
],
'label':['spam','spam','spam','spam','spam','spam','spam','spam','spam','spam','spam','notspam','notspam','notspam','notspam','notspam','notspam','notspam','notspam','notspam']
}
df=pd.DataFrame(data)
df['label'] = df['label'].map({'spam': 1, 'notspam': 0})
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['message'])
y = df['label']
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=MultinomialNB()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)
confusion=confusion_matrix(y_test,y_pred)
new_email=["invoice"]
new_email_vectorized=vectorizer.transform(new_email)
prediction=model.predict(new_email_vectorized)
if prediction==1:
  print("the email is classified as spam")    
else:
  print("the email is classified as not spam")