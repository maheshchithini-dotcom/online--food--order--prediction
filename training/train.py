

# Project Title :
# Online Food Order Prediction

# The objective of this project is to predict whether a customer will place an online food order based on demographic and personal
# attributes such as gender, marital status, monthly income, education, family size, and pin code.
# This is a supervised machine learning classification problem.



import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("training/onlinefoods.csv")
df
df.isnull().sum()
df.info
df.head()
df.shape

df.drop(['Unnamed: 12'], axis=1, inplace = True)

df.drop(['latitude'], axis=1, inplace = True)

df.drop(['longitude'], axis=1, inplace = True)

df.head()

# Exploratory Data Analysis (EDA)
plt.figure(figsize=(15,10))
plt.title("Online Food Order Deccision Based On The Age Of Customer")
sns.countplot(data = df, x = "Age" , order= sorted(df["Age"].unique()))
plt.ylabel("count")
plt.show()
# From the above count plot, it is observed that customers in the age group of 22 to 30 years are more likely to place online food orders.

plt.figure(figsize = (10,15))
plt.title("Online Food Order Decision Based On Age of the Coustomer")
sns.histplot(data = df , x= "Age",kde = True, hue = "Output")
plt.show()


# Customers who place online food orders are mostly concentrated between the ages of 22 and 30, whereas non-ordering customers are more spread across higher age ranges.
plt.figure(figsize=(10,15))
plt.title("Online Food Order Decisions Based on the Size of Family of the Customer")
sns.countplot(data = df , x= "Family size")
plt.ylabel("count")
plt.show()


# Families with 2 or 3 members are ordering food often
plt.figure(figsize =(10,15))
plt.title("Online Food Order Decisions Based on the Size of Family of the Custome")
sns.histplot(data = df , x="Family size" , hue = "Output", kde = True)
plt.show()


plt.figure(figsize=(10,15))
plt.title("Online Food Order Decisions Based on the Educational Qualifications of the Customer")
sns.countplot(data = df , x= "Educational Qualifications" , order = df["Educational Qualifications"].value_counts().index)
plt.ylabel("count")
plt.show()

# looking who oreder food more : " male or female "
counts = df["Gender"].value_counts()
plt.pie(counts , labels = counts.index , autopct ="%1.1f%%")
plt.axis=("equal")
plt.show()
# According to above pie chart, male customers have ordered more compared to females


#lets create a dataset df1 of all customers who are ordering food again
df1 = df.query("Output == 'Yes' ")
df1.head()


income = df["Monthly Income"].value_counts()
plt.pie(income , labels = income.index , autopct = "%1.1f%%")
plt.axis = ("equal")
plt.show()

# According to pie chart, frequent orders are from the customers who do not have any income. They can be housewifes or students



#converting categorical into  numerical values
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
df["Marital Status"] = df["Marital Status"].map({"Married": 2, "Single": 1, "Prefer not to say": 0})
df["Occupation"] = df["Occupation"].map({"Student": 1, "Employee": 2, "Self Employeed": 3, "House wife": 4})
df["Educational Qualifications"] = df["Educational Qualifications"].map({"Graduate": 1, "Post Graduate": 2, "Ph.D": 3, "School": 4, "Uneducated": 5})
df["Monthly Income"] = df["Monthly Income"].map({"No Income": 0, "25001 to 50000": 5000, "More than 50000": 7000, "10001 to 25000": 25000, "Below Rs.10000": 10000})
df["Feedback"] = df["Feedback"].map({"Positive": 1, "Negative ": 0})

df.head(34)


df.shape


plt.figure(figsize= (12,5))
numerical_df = df.select_dtypes(include =(float , int))
sns.heatmap(numerical_df.corr(),annot = True)
plt.show()


#Train the model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score , confusion_matrix
from sklearn.ensemble import RandomForestClassifier
x = df.drop('Output',axis = 1)
y = df['Output']
x_train ,x_test, y_train ,y_test = train_test_split( x,y , test_size = 0.10 ,stratify = y,random_state =42)
model1 = RandomForestClassifier(n_estimators = 100,max_depth = 10 ,min_samples_split = 10)
model1.fit(x_train ,y_train)


# In[66]:


y_pred= model1.predict(x_test)
o1= accuracy_score(y_test , y_pred)
print("acc:",o1)
print("c:", confusion_matrix(y_test ,y_pred))


# In[67]:


from sklearn.linear_model import LogisticRegression
model2 = LogisticRegression()
model2.fit(x_train,y_train)


# In[68]:


y_pred2 = model2.predict(x_test)
o2 = accuracy_score(y_test , y_pred2)
print(o2)
print(confusion_matrix(y_test , y_pred2))


# In[69]:


from sklearn.naive_bayes import GaussianNB

model3 = GaussianNB()
model3.fit(x_train,y_train)


# In[70]:


y_pred3 = model3.predict(x_test)
o3 = accuracy_score(y_test,y_pred3)
print("acc:" ,o3)
print(confusion_matrix(y_test,y_pred3))


# In[71]:


from sklearn.svm import SVC
model4 = SVC(kernel = "rbf" ,C= 1 , gamma = "scale")
model4.fit(x_train ,y_train)


# In[72]:


y_pred4= model4.predict(x_test)
o4 = accuracy_score(y_test ,y_pred4)
print("acc:", o4)
print(confusion_matrix(y_test , y_pred4))


# In[73]:


from sklearn.tree import DecisionTreeClassifier
model5 = DecisionTreeClassifier(criterion="entropy")
model5.fit(x_train, y_train)


# In[74]:


y_pred5 = model5.predict(x_test)
o5 = accuracy_score(y_test ,y_pred5)
print("acc:",o5)
print(confusion_matrix(y_test , y_pred5))


# In[75]:


from sklearn.ensemble import AdaBoostClassifier
model6 = AdaBoostClassifier()
model6.fit(x_train ,y_train)


# In[76]:


y_pred6 = model6.predict(x_test)
o6 = accuracy_score(y_test ,y_pred6)
print("acc:", o6)
print(confusion_matrix(y_test,y_pred6))


# In[77]:


accuracy_score = [o1,o2,o3,o4,o5,o6]
names = ["RandomForest","Logisticregression","GaussianNB","SVC","DecisionTree","AdaBoost"]
clf = {
        "RandomForest":o1,
        "Logisticregression":o2,
        "GaussianNB":o3,
        "SVC":o4,
        "DecisionTree":o5,
        "AdaBoost":o6
}


# In[78]:


for names , accuracy in clf.items():
    print("fro",names)
    print("Accuracy-",accuracy)


# In[80]:


from tabulate import tabulate
accuracy_score = [
    0.9230769230769231,
    0.7948717948717948,
    0.8717948717948718,
    0.7692307692307693,
    0.7948717948717948,
    0.8461538461538461
]
names = [
    "RandomForest",
    "Logisticregression",
    "GaussianNB",
    "SVC",
    "DecisionTree",
    "AdaBoost"
]

data = pd.DataFrame({
      "Classifier":names,
"accuracy":accuracy_score,})
print(tabulate(data ,headers = "keys", tablefmt = "fancy_grid"))


# In[81]:


plt.figure(figsize=(8, 5))
sns.barplot(x='Classifier',y='accuracy', data=data, palette='Set1')
plt.title('Count of Classifiers')
plt.xlabel('Count')
plt.ylabel('Classifier')
plt.show()


# ANALYSIS : Random Forest Gives The Heighest Accuracy

# # Now Taking the User Input To Predict The Whether The Coustomer Food Oder or not using: gender , income, matrial status , family status ,Age ,feedbaack
# 
# 
# 
# 

# In[82]:


print("Enter Customer Details to Predict If the Customer Will Order Again")
a = int(input("Enter the Age of the Customer: "))
b = int(input("Enter the Gender of the Customer (1 = Male, 0 = Female): "))
c = int(input("Marital Status of the Customer (1 = Single, 2 = Married, 3 = Not Revealed): "))
d = int(input("Occupation of the Customer (Student = 1, Employee = 2, Self Employeed = 3, House wife = 4): "))
e = int(input("Monthly Income: "))
f = int(input("Educational Qualification (Graduate = 1, Post Graduate = 2, Ph.D = 3, School = 4, Uneducated = 5): "))
g = int(input("Family Size: "))
h = int(input("Pin Code: "))
i = int(input("Review of the Last Order (1 = Positive, 0 = Negative): "))
features = np.array([[a,b,c,d,e,f,g,h,i]])
print("Finding If The Customer Will Oder Again:" , model1.predict(features))

import joblib

joblib.dump(model1, "model.pkl")
print("Model saved successfully!")



