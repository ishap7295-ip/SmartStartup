from sklearn.svm import SVC 
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pickle 
import json

class SVMModel:
    def train_svm(X_train, X_test, y_train, y_test):
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm",SVC(
                kernel="rbf",
                probability= True
            ))
        ])
        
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
        
        with open("Models/SVM_model.json","w") as f:
            json.dump(metrics,f)
        
        ##save model
        pickle.dump(model, open("Models/SVM_model.pkl","wb")) ##wb=to write in binary and this line save the model 
        return model