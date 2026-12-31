from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import json
import pickle

class XGBoostModel:
    def train_xgboost(X_train, X_test, y_train, y_test):
        model = XGBClassifier(
            n_estimators=100, 
            max_depth=4, 
            learning_rate=0.1, 
            random_state=42, 
            eval_metric="logloss"
        )
        model.fit(X_train, y_train)
        
        ##Prediction
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
                        
        ##Accuracy score
        train_acc = accuracy_score(y_train,y_train_pred)
        test_acc = accuracy_score(y_test,y_test_pred)
                        
        print("Logistic Model Train Accuracy :",train_acc)
        print("Logistic Model Test Accuracy :",test_acc)
                
        ##save metrics
        metrics = {
            "train_accuracy" : train_acc,
            "test_accuracy" : test_acc
        }      
                
        with open("Models/XGBoost_model.json","w") as f:
            json.dump(metrics,f)
                
        ##save model
        pickle.dump(model, open("Models/XGBoost_model.pkl","wb")) ##wb=to write in binary and this line save the model 
        return model
