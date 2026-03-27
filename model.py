import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle
import pandas as pd

data = pd.DataFrame({
    'cgpa': [6,7,8,9,7.5,8.5,6.5,7.2],
    'aptitude': [60,70,80,90,50,75,85,65],
    'communication': [5,6,7,8,4,6,7,5],
    'projects': [1,2,3,4,1,2,3,2],
    'placed': [0,1,1,1,0,1,1,0]
})
x=data[['cgpa','aptitude','communication','projects']]
y=data['placed']

model=LogisticRegression()
model.fit(x,y)

pickle.dump(model,open('model.pkl','wb'))
# wb-write binary
print("Model trained and saved successfully!")