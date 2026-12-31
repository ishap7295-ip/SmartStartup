from sklearn.ensemble import RandomForestClassifier
import pickle
import json
from sklearn.metrics import accuracy_score

class RandomForestModel:
    def train_rf(X_train,X_test,y_train,y_test):
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train,y_train)
         
        
        ##Prediction
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        ##Accuracy score
        train_acc = accuracy_score(y_train,y_train_pred)
        test_acc = accuracy_score(y_test,y_test_pred)
        
        print("Random Forest Train Accuracy :",train_acc)
        print("Random Forest Test Accuracy :",test_acc)
        
        ##save metrics
        metrics = {
            "train_accuracy" : train_acc,
            "test_accuracy" : test_acc
        }      
        
        with open("Models/rf_model.json","w") as f:
          json.dump(metrics,f)
        
        ##save model
        pickle.dump(model, open("Models/rf_model.pkl","wb")) 
        
        return model